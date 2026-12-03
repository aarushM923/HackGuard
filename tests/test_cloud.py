import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = ["cloud/watchdog.sh", "cloud/user_data.sh", "cloud/remote_setup.sh", "cloud/remote_run.sh"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_shell_scripts_have_valid_syntax(script: str) -> None:
    # `bash -n` reads a script and reports syntax errors without running anything.
    subprocess.run(["bash", "-n", script], check=True)


def test_user_data_embeds_the_watchdog() -> None:
    user_data = Path("cloud/user_data.sh").read_text().replace("__WATCHDOG_SCRIPT__", Path("cloud/watchdog.sh").read_text())
    assert "__WATCHDOG_SCRIPT__" not in user_data
    assert "IDLE_MINUTES=30" in user_data and "shutdown -h now" in user_data
    assert "systemctl enable --now hackguard-watchdog.timer" in user_data
    subprocess.run(["bash", "-n"], input=user_data, text=True, check=True)


def test_launch_settings() -> None:
    from hackguard.cloud import ec2
    assert ec2.INSTANCE_TYPE == "g5.2xlarge"
    source = Path("hackguard/cloud/ec2.py").read_text()
    assert 'InstanceInitiatedShutdownBehavior="stop"' in source  # watchdog shutdown stops, never deletes
    assert '".env"' in source  # .env (with AWS keys) is never copied to the machine


def test_launch_tries_the_next_zone_only_when_there_is_no_capacity() -> None:
    from typing import Any

    from botocore.exceptions import ClientError

    from hackguard.cloud import ec2

    class FakeEC2:
        exceptions = SimpleNamespace(ClientError=ClientError)  # boto3 clients carry their error types here

        def __init__(self, errors: dict[str, str]) -> None:
            self.errors, self.tried = errors, []  # type: ignore[var-annotated]

        def describe_instance_type_offerings(self, **kwargs: Any) -> dict[str, Any]:
            return {"InstanceTypeOfferings": [{"Location": "z2"}, {"Location": "z1"}]}

        def run_instances(self, Placement: dict[str, str], **kwargs: Any) -> dict[str, Any]:  # noqa: N803
            zone = Placement["AvailabilityZone"]
            self.tried.append(zone)
            if zone in self.errors:
                raise ClientError({"Error": {"Code": self.errors[zone], "Message": ""}}, "RunInstances")
            return {"zone": zone}

    full = FakeEC2({"z1": "InsufficientInstanceCapacity"})
    assert ec2._run_in_any_zone(full, {}) == {"zone": "z2"} and full.tried == ["z1", "z2"]
    denied = FakeEC2({"z1": "UnauthorizedOperation"})
    with pytest.raises(ClientError):
        ec2._run_in_any_zone(denied, {})
    assert denied.tried == ["z1"]
