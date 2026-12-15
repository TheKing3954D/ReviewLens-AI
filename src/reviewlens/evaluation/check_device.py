"""Run a small synthetic MPS training-step diagnostic."""

import json
import os
import platform


def diagnose():
    report = {
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "pytorch": None,
        "mps_built": None,
        "mps_available": None,
        "cpu_fallback_necessary": True,
        "checks_passed": [],
    }
    stage = "import"
    try:
        import torch

        stage = "MPS detection"
        report["pytorch"] = torch.__version__
        report["mps_built"] = torch.backends.mps.is_built()
        report["mps_available"] = torch.backends.mps.is_available()
        if not report["mps_available"]:
            report["issue"] = (
                "PyTorch was built without MPS support."
                if not report["mps_built"]
                else "PyTorch has MPS support but is_available() returned False."
            )
            return report

        stage = "CPU fallback configuration"
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK to verify native MPS execution.")
        stage = "tensor operation"
        values = torch.ones((2, 3), device="mps") + 1
        if values.device.type != "mps" or not (values.cpu() == 2).all():
            raise RuntimeError("Unexpected result from MPS addition.")
        report["checks_passed"].append(stage)

        stage = "forward"
        model = torch.nn.Linear(3, 1, bias=False, device="mps")
        with torch.no_grad():
            model.weight.fill_(0.25)
        loss = model(values).square().mean()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss.")
        report["checks_passed"].append(stage)

        stage = "backward"
        loss.backward()
        if model.weight.grad is None or not torch.isfinite(model.weight.grad).all().item():
            raise RuntimeError("Missing or non-finite gradient.")
        report["checks_passed"].append(stage)

        stage = "optimiser update"
        before = model.weight.detach().clone()
        torch.optim.SGD(model.parameters(), lr=0.01).step()
        if torch.equal(before.cpu(), model.weight.detach().cpu()):
            raise RuntimeError("Optimiser did not change the weights.")
        report["checks_passed"].append(stage)

        stage = "synchronisation"
        torch.mps.synchronize()
        report["checks_passed"].append(stage)
        report["cpu_fallback_necessary"] = False
    except Exception as exc:
        report["issue"] = f"{stage}: {type(exc).__name__}: {exc}"
    finally:
        if report["cpu_fallback_necessary"]:
            report["recommendation"] = "Select the CPU explicitly for future smoke tests."
    return report


def main():
    report = diagnose()
    print(json.dumps(report, indent=2))
    return int(report["cpu_fallback_necessary"])


if __name__ == "__main__":
    raise SystemExit(main())
