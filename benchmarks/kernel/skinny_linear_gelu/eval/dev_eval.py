from ibench.kits.tensor_task import main

CASES = [(1, 1024, 2048), (32, 2048, 4096), (256, 1024, 3072)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1256, verify=False))
