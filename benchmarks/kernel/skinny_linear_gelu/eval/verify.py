from ibench.kits.tensor_task import main

CASES = [(3, 256, 384), (1, 4096, 4096), (17, 1536, 5120), (384, 2048, 4096)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841866, verify=True))
