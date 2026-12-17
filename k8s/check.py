# проверка конфигурации Kubernetes 
# запуск uv run python k8s/check.py
#
# надо kind-кластер запущен, поды pressure-api в Running,
# порт-форвард на 8080 (или укажи свой через --port).

import argparse
import subprocess
import sys

import requests

NAMESPACE = "pressure-stage"
API_KEY = "my-secret-key-123"
BASE_URL = "http://127.0.0.1:8080"


def run(cmd):
    """Выполняет команду и возвращает (код возврата, stdout, stderr)."""
    result = subprocess.run(cmd, capture_output=True, text=True, shell=True)
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def check_pods_running():
    code, out, _ = run(f"kubectl -n {NAMESPACE} get pods -l app=pressure-api --no-headers")
    if code != 0:
        return False, "не удалось получить поды"
    lines = [l for l in out.splitlines() if l.strip()]
    if len(lines) < 3:
        return False, f"подов меньше 3: {len(lines)}"
    for line in lines:
        if "Running" not in line:
            return False, f"под не в Running: {line}"
    return True, f"{len(lines)} подов в Running"


def check_pvc_bound():
    code, out, _ = run(f"kubectl -n {NAMESPACE} get pvc pressure-models --no-headers")
    if code != 0:
        return False, "PVC не найден"
    if "Bound" not in out:
        return False, f"PVC не Bound: {out}"
    return True, "PVC Bound"


def check_quota():
    code, out, _ = run(f"kubectl -n {NAMESPACE} describe quota pressure-quota")
    if code != 0:
        return False, "квота не найдена"
    if "limits.cpu" not in out:
        return False, "в квоте нет limits.cpu"
    return True, "квота на месте (limits.cpu)"


def check_health():
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        data = r.json()
        if data.get("version") != "0.1.0":
            return False, f"version={data.get('version')}, ожидалось 0.1.0"
        return True, f"version={data.get('version')}"
    except Exception as e:
        return False, f"ошибка запроса: {e}"


def check_predict_no_key():
    try:
        r = requests.post(f"{BASE_URL}/predict", json={"features": [[15.0, 60.0, 5.0, 12.0]]}, timeout=5)
        if r.status_code != 401:
            return False, f"HTTP {r.status_code}, ожидалось 401"
        return True, "401 без ключа"
    except Exception as e:
        return False, f"ошибка запроса: {e}"


def check_predict_with_key():
    try:
        r = requests.post(
            f"{BASE_URL}/predict",
            json={"features": [[15.0, 60.0, 5.0, 12.0]]},
            headers={"X-API-Key": API_KEY},
            timeout=5,
        )
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}, ожидалось 200"
        pred = r.json()["predictions"][0]
        if not (900 < pred < 1100):
            return False, f"предсказание {pred} вне диапазона 900..1100"
        return True, f"200, prediction={pred:.2f}"
    except Exception as e:
        return False, f"ошибка запроса: {e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    global BASE_URL
    BASE_URL = f"http://127.0.0.1:{args.port}"

    checks = [
        ("pods running", check_pods_running),
        ("pvc bound", check_pvc_bound),
        ("quota", check_quota),
        ("health", check_health),
        ("predict without key -> 401", check_predict_no_key),
        ("predict with key -> 200", check_predict_with_key),
    ]

    failed = 0
    for name, fn in checks:
        ok, msg = fn()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {msg}")
        if not ok:
            failed += 1

    print()
    if failed == 0:
        print("все ок")
        sys.exit(0)
    else:
        print(f"FAIL {failed} ")
        sys.exit(1)


if __name__ == "__main__":
    main()