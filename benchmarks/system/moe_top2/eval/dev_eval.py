from ibench.kits.tensor_task import main

CASES = [(23, 64, 128, 4, 0), (512, 256, 512, 8, 15), (1024, 256, 512, 16, 85)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1307, verify=False))
