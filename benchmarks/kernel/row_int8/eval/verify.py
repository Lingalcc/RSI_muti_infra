from ibench.kits.tensor_task import main

CASES = [(9, 191), (4096, 768), (1024, 4097), (512, 16384)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841832, verify=True))
