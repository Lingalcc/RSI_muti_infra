from ibench.kits.tensor_task import main

CASES = [(17, 255), (512, 4096), (256, 11008)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1222, verify=False))
