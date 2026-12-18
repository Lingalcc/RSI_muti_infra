from ibench.kits.tensor_task import main

CASES = [(11, 64, 256), (384, 512, 8192), (1024, 512, 32768)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1341, verify=False))
