# SmolVLA cube manipulation

Training code, demonstrations, and checkpoints for placing a cube of a requested color in a tray. The run fine-tuned `lerobot/smolvla_base` using a wrist camera and six robot state values. It sampled 20 demonstrations for each of six colors from 300 available episodes. The 120 training episodes contain 79,795 frames. Training completed 20,000 steps with batch size 8. The final logged training loss was 0.022. Physical robot performance has not been evaluated in this run.

## Files

- `train.py` prepares the local dataset and launches training. The original frame data and metadata are under `data/` and `meta/`. The prepared metadata and exact episode list are under `smol_120_v1_dataset/`.
- `train.log` and `setup.log` are the original logs.
- The [training release](https://github.com/TianaiYue/cubes-smolvla/releases/tag/smol-120-v1) contains the wrist-camera videos, every 2,000-step checkpoint with its optimizer and training state, and a standalone final model ZIP. Browse the [checkpoint directory](smol_120_v1/checkpoints) on main for model configurations, processor files, training state metadata, and per-step download links. To restore model weights and optimizer tensors at their original paths, download the desired checkpoint TAR and extract it at the repository root. Extract the video TAR at the repository root to restore the dataset. SHA256SUMS lists the asset hashes.
- `upstream/lerobot/` contains the inference and robot control source files from the installed Hugging Face LeRobot 0.4.4 package, with its license. Use the installed package to run these modules.

## Train

Use Python 3.11. The run used PyTorch 2.8.0, torchvision 0.23.0, torchcodec 0.6.0, and LeRobot 0.4.4. After extracting the videos, run the following from the repository root on a CUDA machine.

```bash
pip install 'lerobot[smolvla]==0.4.4' 'torch==2.8.0' 'torchvision==0.23.0' 'torchcodec==0.6.0'
python train.py --device cuda --output ./runs
```

## Load the final model

Download `smol_120_v1_020000.zip` from the release, then run `unzip smol_120_v1_020000.zip -d final_model`. Set LeRobot's `--policy.path=./final_model` and configure the robot and wrist camera for your hardware. The training camera key is `observation.images.wrist`. An example task is `Place the red cube in the tray.`

## Continued training to 100,000 steps

The [brightness-augmented run](smol_120_v1_bright100k/) resumed the 20,000-step checkpoint and trained to step 100,000. The [training log](smol_120_v1_bright100k/train.log) and [launcher](smol_120_v1_bright100k/run.sh) are available alongside the checkpoint configurations. The launcher records the original cluster paths.

The [100k release](https://github.com/TianaiYue/cubes-smolvla/releases/tag/smol-120-v1-bright100k) includes all 16 new checkpoints at 5,000-step intervals and standalone inference models at steps 60,000, 80,000 and 100,000. For robot inference, download the [final model ZIP](https://github.com/TianaiYue/cubes-smolvla/releases/download/smol-120-v1-bright100k/smol_120_v1_bright100k_100000.zip), extract it, and point LeRobot's `--policy.path` at the extracted directory.
