from ibench.kits.tensor_task import main

CASES = [(53, 97), (8192, 256), (1536, 2051), (192, 16384)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841798, verify=True))
