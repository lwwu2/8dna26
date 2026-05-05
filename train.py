import torch
import torch.nn as nn
import torch.nn.functional as NF
from torch.utils.data import DataLoader,TensorDataset

import lightning as pl
from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint


from utils.dataset import PathSamplingDataset
from utils.light_transport import render_simple
from models.eight_dna import EightDNA

from pathlib import Path
from omegaconf import OmegaConf
from argparse import ArgumentParser



class ModelTrainer(pl.LightningModule):
    def __init__(self, hparams, *args, **kwargs):
        super(ModelTrainer,self).__init__()
        self.save_hyperparameters(hparams)
        
        self.model = EightDNA(**hparams.model)

        self.train_dataset = PathSamplingDataset(scene=hparams.scene,bounce=hparams.bounce,device=hparams.device,**hparams.dataset)
        self.val_dataset = TensorDataset(torch.zeros(1,1))

    def __repr__(self,):
        return repr(self.hparams)
    
    def configure_optimizers(self,):
        opt = torch.optim.Adam
        optimizer = opt(self.model.parameters(),lr=self.hparams.learning_rate)
        return optimizer
    
    def on_train_epoch_start(self,):
        # re-generated dataset periodically
        if self.current_epoch%self.hparams.dataset_reload==0:
            torch.cuda.empty_cache()
            self.train_dataset.reload(torch.randint(0,torch.iinfo(torch.int32).max,(1,)).item())
        torch.cuda.empty_cache()
        self.train_dataset.resample()
        torch.cuda.empty_cache()
    
    def train_dataloader(self,):
        return DataLoader(self.train_dataset, shuffle=False, batch_size=None)
    
    def val_dataloader(self,):
        return DataLoader(self.val_dataset, shuffle=False, batch_size=None)
    
    def training_step(self, batch, batch_idx):
        xi,wi = batch['xi'],batch['wi']
        xo,wo = batch['xo'],batch['wo']
        throughput,mask = batch['throughput'],batch['mask']
        
        if not mask.any():
            print('No valid samples')
            return None
        
        xi,wi = xi[mask],wi[mask]
        xo,wo = xo[mask],wo[mask]
        throughput = throughput[mask]
        
        logpdf,albedo = self.model(xi,wi,xo,wo)
        
        loss_albedo = NF.mse_loss(throughput,albedo)
        loss_pdf = -(throughput*logpdf).mean()
        loss = loss_pdf + loss_albedo
        
        if loss.isnan() or loss.isinf():
            print('NaN loss')
            #torch.save(batch,'logs/batch.pth')
            #torch.save(self.model.state_dict(),'logs/model.pth')
            #torch.cuda.synchronize()
            return None
        
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/loss_pdf', loss_pdf, prog_bar=False)
        self.log('train/loss_albedo', loss_albedo, prog_bar=False)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        
        img_est,img_gt = render_simple(
            self.model,self.train_dataset.scene,
            self.hparams.val_spp,self.hparams.val_seed,
            bounce=self.train_dataset.bounce)
        loss = NF.mse_loss(img_est,img_gt)
        
        img = torch.cat([img_est,img_gt],1).pow(1/2.2).clamp(0,1)
        self.logger.experiment.add_image('val/image_{}'.format(batch_idx),
            img.permute(2,0,1),self.current_epoch)
        
        self.log('val/loss',loss)
        return




if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--max_epochs', type=int, default=30)
    parser.add_argument('--log_path', type=str, default='./logs')
    parser.add_argument('--resume', dest='resume', action='store_true')
    parser.set_defaults(resume=False)
    parser.add_argument('--device', type=int, required=False,default=None)
    parser.add_argument('--seed', type=int, default=9)


    args,overrides = parser.parse_known_args()
    args = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.create(vars(args)), OmegaConf.from_dotlist(overrides))
    
    
    if args.experiment_name is None:
        args.experiment_name = f'{args.scene}_b{args.bounce}'
    
    pl.seed_everything(args.seed)

    experiment_name = args.experiment_name
    log_path = Path(args.log_path)
    
    
    exp_version = 0
    while (log_path/experiment_name/'last.ckpt').exists() and not args.resume:
        experiment_name = f'{args.experiment_name}_v{exp_version}'
        exp_version += 1


    logger = TensorBoardLogger(log_path, name=experiment_name, version=0)


    checkpoint_path = log_path / experiment_name
    checkpoint_path.mkdir(parents=True,exist_ok=True)
    checkpoint_callback = ModelCheckpoint(checkpoint_path, monitor='val/loss',mode='min', 
                                    save_top_k=8, save_last=True, every_n_epochs=1)
    
    
    last_ckpt = checkpoint_path / 'last.ckpt' if args.resume else None
    if (last_ckpt is None) or (not (last_ckpt.exists())):
        last_ckpt = None
    else:
        last_ckpt = str(last_ckpt)
    

    # setup model trainer
    model = ModelTrainer(args)
    
    trainer = Trainer(
        accelerator='gpu', devices=[args.device], 
        logger=logger,
        callbacks=[checkpoint_callback],
        log_every_n_steps=1,
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=args.check_val,
        gradient_clip_val=args.gradient_clip_val
    )
    
    trainer.fit(
        model, 
        ckpt_path=last_ckpt, 
    )
    trainer.save_checkpoint(checkpoint_path/"final.ckpt")