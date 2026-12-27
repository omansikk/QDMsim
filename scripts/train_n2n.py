"""Train the Noise2Noise denoiser (see RUN_GPU.md, section "Noise2Noise"). Rerun to resume.

    python scripts/train_n2n.py --data data/n2n --run runs/n2n
"""
from qdmsim.learn.n2n import main

if __name__ == "__main__":
    main()
