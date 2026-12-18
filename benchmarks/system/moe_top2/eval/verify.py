from ibench.kits.tensor_task import main

CASES = [(13, 64, 96, 8, 100), (256, 512, 768, 8, 5), (1537, 256, 512, 16, 92), (2048, 384, 768, 16, 45)]

if __name__ == "__main__":
    raise SystemExit(main(CASES, 841917, verify=True))
