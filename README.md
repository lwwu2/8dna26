# 8DNA: 8D Neural Asset Light Transport by Distribution Learning

This repo contains the implementation of SIGGRAPH 2026 paper: **8D Neural Asset Light Transport by Distribution Learning**.

### [Paper](https://arxiv.org/pdf/2604.25129) | [Citation](#citation)

## Setup

```shell
conda create -n 8dna 
conda activate 8dna

pip install -r requirements.txt
```

### Assets and pre-trained weights
- Assets presented in the paper can be found [here](https://drive.google.com/file/d/1qzjHv7-5sBBcVc5fQhAJQyXoZpG3M8Cg/view?usp=sharing)
- Pre-trained weights for the assets can be found [here](https://drive.google.com/file/d/1WeYpquFoDTZzbwpHotiwIRwKdBskULcY/view?usp=sharing)


## Training and inference

Place each asset in `scenes/<asset-name>`, then launch training with:

```shell
python train.py --device <gpu-id> scene=<asset-name>
```

To render the asset, see `demo/demo.ipynb`.


## Citation

```bibtex
@inproceedings{wu20258dna,
    title={8DNA: 8D Neural Asset Light Transport by Distribution Learning}, 
    author={Wu, Liwen and Lu, Haolin and Xu, Bing and Hašan, Miloš and Ramamoorthi, Ravi},
    booktitle={SIGGRAPH},
    year={2026}
}
```
