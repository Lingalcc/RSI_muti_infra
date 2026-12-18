from ibench.kits.tensor_task import main

CASES = [(29, 128, 512), (257, 384, 16384), (1024, 768, 24576), (1536, 512, 32768)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841951, verify=True))
