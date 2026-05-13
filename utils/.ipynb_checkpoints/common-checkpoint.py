from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
import math
import torch
from einops import rearrange
def plt_sequence(data_point):
    if 1<data_point.shape[1]:
        col=int(math.sqrt(data_point.shape[1]))
        data_point=torch.clamp(data_point, min=0.0, max=1.0) 
        # Create a 4x4 grid of subplots
        data_point=data_point.permute(1,0,2,3)
        fig, axes = plt.subplots(col, col, figsize=(7, 7))
        
        # Flatten the axes array for easy iteration
        axes = axes.flatten()
        
        for i in range(col*col):
            # Display the image in the corresponding subplot
            axes[i].imshow(to_pil_image(data_point[i]))
            axes[i].axis('off')  # Turn off axis labels
        
        plt.tight_layout()
        plt.show() 
    else:
        data_point=data_point.permute(1,2,3,0)[0]
        img = data_point.detach().cpu()
        img = img.numpy()
        plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
        plt.axis('off')
        plt.show()
from torchvision import transforms

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
denormalize = transforms.Compose([
        transforms.Normalize(mean=[0., 0., 0.], std=[1./s for s in std]),  # reverse std step
        transforms.Normalize(mean=[-m for m in mean], std=[1., 1., 1.])    # reverse mean step
    ])
def denorm_tensor(x):
    return denormalize(x.permute(1,0,2,3)).permute(1,0,2,3)

def parameter_count(model):
    s=0
    for p in model.parameters():
        s+=p.numel()
    return s
import os
import torch
import torchvision
from torchvision.utils import make_grid
from tqdm.notebook import tqdm
def sample_diffusion(model, scheduler, path, vae,xt,hops):
    _,_,T,_,_=xt.shape
    if not os.path.exists(path):
        os.mkdir(path)
    xt[:,:,1:4,:,:]=torch.randn_like(xt)[:,:,1:T-1,:,:]
    device = 'cuda'  # Ensure you're using GPU; change to 'cpu' if needed
    print(xt.shape)
    im_size = 20
    #xt = torch.randn(1, 2, 5, 20, 20).to(device)
    
    for i in tqdm(reversed(range(1000))):
        with torch.no_grad():
            noise_pred = model(xt,torch.ones(xt.shape[0]).to(device)*i,hops)# torch.as_tensor(i).unsqueeze(0).to(device),hops)
            
            xt_prim, x0_pred = scheduler.sample_prev_timestep(xt[:,:,1:T-1,:,:], noise_pred[:,:,1:T-1,:,:], torch.as_tensor(i).to(device))
            xt[:,:,1:4,:,:]=xt_prim
            # Save x0
            if i % 100 == 0 or i%999==0:
                # Ensure the tensor is detached and moved to CPU before processing
                ims = torch.clamp(xt.detach(), -1., 1.).cpu()
                
                # Concatenate with a zero channel; ensure proper dimensions
                # Note: If 'ims' has more than one sample, this will create a batch dimension
                ims = torch.cat([ims, torch.zeros((len(ims), 1, 5, 20, 20))], dim=1)
                
                # Rearrange to fit grid
                rearranged_ims = rearrange(ims,"b c t h w -> (b t) c h w")
                
                # Decode using VAE (if needed) and clamp again if necessary
                latents = rearrange(xt, "b c t h w -> (b t) c h w").detach().cpu()*6
                ims_decoded = vae.decoder(latents.to(device))
                
                # If decoding is done, ensure it's detached and clamped before grid creation
                ims_final = torch.clamp((rearranged_ims + 1) / 2, 0., 1.)
                
                grid = make_grid(ims_final, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                
                img.save(os.path.join(path, f' latent x0_{i}.png'))
                img.close()
                ##################################
                ims_final = torch.clamp((ims_decoded.detach().cpu() + 1) / 2, 0., 1.)
                
                grid = make_grid(ims_final, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                
                img.save(os.path.join(path, f' x0_{i}.png'))
                img.close()
