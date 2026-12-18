from ibench.kits.tensor_task import main

CASES = [(7, 1025), (256, 11008), (1024, 4096)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 1205, verify=False))
