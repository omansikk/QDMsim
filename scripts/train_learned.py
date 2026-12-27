"""Train the U-Net (see RUN_GPU.md for the settings). Rerun to resume.

    python scripts/train_learned.py --data data/learn --run runs/unet
"""
from qdmsim.learn.train import main

if __name__ == "__main__":
    main()
