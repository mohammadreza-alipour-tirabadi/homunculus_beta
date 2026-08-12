from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
import math
import torch
from einops import rearrange
device = "cuda" if torch.cuda.is_available() else "cpu"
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
Mean1= torch.tensor([-0.4336,  0.4225, -0.2880]).to(device)
Std1=torch.tensor([2.8167, 1.3764, 1.7113]).to(device)




Mean = torch.tensor([-0.2630,  0.1675,  0.1721]).to(device)
Std  = torch.tensor([1.7330, 2.0115, 1.2182]).to(device)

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
def sample_diffusion(model, scheduler, path, vae,xt,hops,device="cuda"):
    _,_,T,_,_=xt.shape
    if not os.path.exists(path):
        os.mkdir(path)
    xt[:,:,1:4,:,:]=torch.randn_like(xt)[:,:,1:T-1,:,:]
    device = device  # Ensure you're using GPU; change to 'cpu' if needed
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
import os
import torch
import torchvision
from torchvision.utils import make_grid
def sample_diffusion_no_latent(model, scheduler, path, xt, hops, device_samp="cuda:1"):
    _, C, T, H, W = xt.shape   # C is now 4
    if not os.path.exists(path):
        os.mkdir(path)

    # Randomise middle frames (indices 1,2,3 if T=5)
    xt[:, :, 1:4, :, :] = torch.randn_like(xt)[:, :, 1:T-1, :, :]

    print(xt.shape)
    im_size = H  # assuming square images

    for i in reversed(range(1000)):
        with torch.no_grad():
            noise_pred = model(xt, torch.ones(xt.shape[0]).to(device_samp) * i, hops)

            xt_prim, x0_pred = scheduler.sample_prev_timestep(
                xt[:, :, 1:T-1, :, :],
                noise_pred[:, :, 1:T-1, :, :],
                torch.as_tensor(i).to(device_samp)
            )
            xt[:, :, 1:4, :, :] = xt_prim

            # Save intermediate results
            if i % 100 == 0 or i % 999 == 0:
                # ----- Latent visualization (directly from xt) -----
                ims = torch.clamp(xt.detach(), -1., 1.).cpu()  # (B, C, T, H, W)

                # If latents have 4 channels, use them directly (RGBA).
                # If they have 3 channels, add an alpha channel (zero) to form RGBA.
                # Otherwise fall back to taking the first 3 channels as RGB.
                if C == 4:
                    # Already 4 channels: RGBA
                    ims_vis = ims
                elif C == 3:
                    # Add a fully transparent alpha channel
                    alpha = torch.zeros((len(ims), 1, T, H, W))
                    ims_vis = torch.cat([ims, alpha], dim=1)
                else:
                    # Use only the first 3 channels as RGB (ignore extra channels)
                    ims_vis = ims[:, :3, ...]

                rearranged = rearrange(ims_vis, "b c t h w -> (b t) c h w")
                # Scale from [-1,1] to [0,1] and clamp
                ims_final = torch.clamp((rearranged + 1) /2, 0., 1.)

                grid = make_grid(ims_final, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                img.save(os.path.join(path, f' latent x0_{i}.png'))
                img.close()

def sample_diffusion_4latent_temp(model, scheduler, path, vae, xt, hops, device_samp="cuda:1"):
    _, C, T, H, W = xt.shape   # C is now 4
    if not os.path.exists(path):
        os.mkdir(path)

    # Randomise middle frames (indices 1,2,3 if T=5)
    xt[:, :, 1:4, :, :] = torch.randn_like(xt)[:, :, 1:T-1, :, :]

    print(xt.shape)
    im_size = H  # assuming square images
    
    for i in reversed(range(1000)):
        with torch.no_grad():
            noise_pred = model(xt, torch.ones(xt.shape[0]).to(device_samp) * i, hops)

            xt_prim, x0_pred = scheduler.sample_prev_timestep(
                xt[:, :, 1:T-1, :, :],
                noise_pred[:, :, 1:T-1, :, :],
                torch.as_tensor(i).to(device_samp)
            )
            xt[:, :, 1:4, :, :] = xt_prim

            # Save intermediate results
            if i % 100 == 0 or i % 999 == 0:
                # ----- Latent visualization (directly from xt) -----
                ims=xt.clone()
                for j in range(1,4):
                    ims[:,:,j:j+1,:,:]=ims[:,:,j-1:j+1,:,:].sum(dim=2,keepdim=True)
                ims = torch.clamp(ims.detach(), -1., 1.).cpu()  # (B, C, T, H, W)

                # If latents have 4 channels, use them directly (RGBA).
                # If they have 3 channels, add an alpha channel (zero) to form RGBA.
                # Otherwise fall back to taking the first 3 channels as RGB.
                if C == 4:
                    # Already 4 channels: RGBA
                    ims_vis = ims
                elif C == 3:
                    # Add a fully transparent alpha channel
                    alpha = torch.zeros((len(ims), 1, T, H, W))
                    ims_vis = torch.cat([ims, alpha], dim=1)
                else:
                    # Use only the first 3 channels as RGB (ignore extra channels)
                    ims_vis = ims[:, :3, ...]

                rearranged = rearrange(ims_vis, "b c t h w -> (b t) c h w")
                # Scale from [-1,1] to [0,1] and clamp
                ims_final = torch.clamp((rearranged + 1) /2, 0., 1.)

                grid = make_grid(ims_final, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                img.save(os.path.join(path, f' latent x0_{i}.png'))
                img.close()

                # ----- Decoded image (VAE output) -----
                latents = rearrange(xt, "b c t h w -> (b t) c h w").detach().cpu() * 6
                ims_decoded = vae.decoder(latents.to(device_samp))

                ims_final_dec = torch.clamp((ims_decoded.detach().cpu() + 1)/2, 0., 1.)
                grid = make_grid(ims_final_dec, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                img.save(os.path.join(path, f' x0_{i}.png'))
                img.close()                


import os
import torch
import torchvision
from torchvision.utils import make_grid
from tqdm.notebook import tqdm
def sample_diffusion_autoreg(model, scheduler, path, vae, xt, hops, base_mask=None,device_samp="cuda:1"):
    _, C, T, H, W = xt.shape   # C is now 4
    if not os.path.exists(path):
        os.mkdir(path)

    # Randomise middle frames (indices 1,2,3 if T=5)
    xt[:, :, 1:4, :, :] = torch.randn_like(xt)[:, :, 1:T-1, :, :]

    print(xt.shape)
    im_size = H  # assuming square images
    for reg_step in range(1,T-1):
        for i in reversed(range(1000)):
            with torch.no_grad():
                #print(xt.shape,hops.shape,base_mask.shape)
                noise_pred = model(xt,torch.ones(xt.shape[0]).to(device_samp)*i,hops,base_mask[reg_step-1:reg_step,:,:,:])
                
                xt_prim, x0_pred = scheduler.sample_prev_timestep(xt[:,:,reg_step:reg_step+1,:,:], noise_pred[:,:,reg_step:reg_step+1,:,:], torch.as_tensor(i).to(device_samp))
                xt[:,:,reg_step:reg_step+1,:,:]=xt_prim
    
                # Save intermediate results
               
                    # ----- Latent visualization (directly from xt) -----
        ims = torch.clamp(xt.detach(), -1., 1.).cpu()  # (B, C, T, H, W)
    
        # If latents have 4 channels, use them directly (RGBA).
        # If they have 3 channels, add an alpha channel (zero) to form RGBA.
        # Otherwise fall back to taking the first 3 channels as RGB.
        if C == 4:
            # Already 4 channels: RGBA
            ims_vis = ims
        elif C == 3:
            # Add a fully transparent alpha channel
            alpha = torch.zeros((len(ims), 1, T, H, W))
            ims_vis = torch.cat([ims, alpha], dim=1)
        else:
            # Use only the first 3 channels as RGB (ignore extra channels)
            ims_vis = ims[:, :3, ...]
    
        rearranged = rearrange(ims_vis, "b c t h w -> (b t) c h w")
        # Scale from [-1,1] to [0,1] and clamp
        ims_final = torch.clamp((rearranged + 1) /2, 0., 1.)
        print(ims_final.shape)
        grid = make_grid(ims_final, nrow=5)
        img = torchvision.transforms.ToPILImage()(grid)
        img.save(os.path.join(path, f' latent x0_{reg_step}.png'))
        img.close()
    
        # ----- Decoded image (VAE output) -----
        latents = rearrange(xt, "b c t h w -> (b t) c h w").detach().cpu() * 6
        ims_decoded = vae.decoder(latents.to(device_samp))
    
        ims_final_dec = torch.clamp((ims_decoded.detach().cpu() + 1)/2, 0., 1.)
        grid = make_grid(ims_final_dec, nrow=5)
        img = torchvision.transforms.ToPILImage()(grid)
        img.save(os.path.join(path, f' x0_{reg_step}.png'))
        img.close()







def sample_diffusion_4latent(model, scheduler, path, vae, xt, hops, device_samp="cuda:1"):
    _, C, T, H, W = xt.shape   # C is now 4
    if not os.path.exists(path):
        os.mkdir(path)

    # Randomise middle frames (indices 1,2,3 if T=5)
    xt[:, :, 1:4, :, :] = torch.randn_like(xt)[:, :, 1:T-1, :, :]

    print(xt.shape)
    im_size = H  # assuming square images

    for i in reversed(range(1000)):
        with torch.no_grad():
            noise_pred = model(xt, torch.ones(xt.shape[0]).to(device_samp) * i, hops)

            xt_prim, x0_pred = scheduler.sample_prev_timestep(
                xt[:, :, 1:T-1, :, :],
                noise_pred[:, :, 1:T-1, :, :],
                torch.as_tensor(i).to(device_samp)
            )
            xt[:, :, 1:4, :, :] = xt_prim

            # Save intermediate results
            if i % 100 == 0 or i % 999 == 0:
                # ----- Latent visualization (directly from xt) -----
                ims = torch.clamp(xt.detach(), -1., 1.).cpu()  # (B, C, T, H, W)

                # If latents have 4 channels, use them directly (RGBA).
                # If they have 3 channels, add an alpha channel (zero) to form RGBA.
                # Otherwise fall back to taking the first 3 channels as RGB.
                if C == 4:
                    # Already 4 channels: RGBA
                    ims_vis = ims
                elif C == 3:
                    # Add a fully transparent alpha channel
                    alpha = torch.zeros((len(ims), 1, T, H, W))
                    ims_vis = torch.cat([ims, alpha], dim=1)
                else:
                    # Use only the first 3 channels as RGB (ignore extra channels)
                    ims_vis = ims[:, :3, ...]

                rearranged = rearrange(ims_vis, "b c t h w -> (b t) c h w")
                # Scale from [-1,1] to [0,1] and clamp
                ims_final = torch.clamp((rearranged + 1) /2, 0., 1.)

                grid = make_grid(ims_final, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                img.save(os.path.join(path, f' latent x0_{i}.png'))
                img.close()

                # ----- Decoded image (VAE output) -----
                latents = rearrange(xt, "b c t h w -> (b t) c h w").detach().cpu() * 6
                ims_decoded = vae.decoder(latents.to(device_samp))

                ims_final_dec = torch.clamp((ims_decoded.detach().cpu() + 1)/2, 0., 1.)
                grid = make_grid(ims_final_dec, nrow=5)
                img = torchvision.transforms.ToPILImage()(grid)
                img.save(os.path.join(path, f' x0_{i}.png'))
                img.close()
Mean1= torch.tensor([-0.4336,  0.4225, -0.2880]).to(device)
Std1=torch.tensor([2.8167, 1.3764, 1.7113]).to(device)

import torch

def normalize_std_channelwise(
    tensor: torch.Tensor,
    eps: float = 1e-5,
    channel_dim: int = 1):


    # All dimensions except the channel dimension
    dims = [d for d in range(tensor.ndim) if d != channel_dim]

    # Population statistics (unbiased=False) – standard in normalization
    mean = tensor.mean(dim=dims, keepdim=True)
    std = tensor.std(dim=dims, keepdim=True, unbiased=False)

    return (tensor - mean) / (std + eps)


Mean = torch.tensor([-0.2630,  0.1675,  0.1721]).to(device)
Std  = torch.tensor([1.7330, 2.0115, 1.2182]).to(device)
def denormalize_latents(latents, mean=Mean, std=Std):
    """Denormalize latents of shape (B, C, H, W)."""
    m = mean.view(1, -1, 1, 1)
    s = std.view(1, -1, 1, 1)
    return latents * s + m
                
import os
import torch
import torchvision
from torchvision.utils import make_grid
from tqdm.notebook import tqdm

def sample_diffusion_autoreg_cfg(model, scheduler, path, vae, xt, hops, base_mask=None,device_samp="cuda:1",stepmax=4,w=2):
    Mean = torch.tensor([-0.2630,  0.1675,  0.1721]).to(device)
    Std  = torch.tensor([1.7330, 2.0115, 1.2182]).to(device)
    _, C, T, H, W = xt.shape   # C is now 4
    if not os.path.exists(path):
        os.mkdir(path)

    # Randomise middle frames (indices 1,2,3 if T=5)
    xt[:, :, 1:4, :, :] = torch.randn_like(xt)[:1, :, 1:T-1, :, :].repeat(3,1,1,1,1)
    
    print(xt.shape)
    im_size = H  # assuming square images
    for reg_step in range(1,stepmax):
        
        for i in reversed(range(1000)):
            
            with torch.no_grad():
                #print(xt.shape,hops.shape,base_mask.shape)
                noise_pred = model(xt,torch.ones(xt.shape[0]).to(device_samp)*i,hops,base_mask[reg_step-1:reg_step,:,:,:])
                noise_pred[:2,:,:,:,:]=(noise_pred[1:2]+w*(noise_pred[0:1]-noise_pred[1:2])).repeat(2,1,1,1,1)
                xt_prim, x0_pred = scheduler.sample_prev_timestep(xt[:,:,reg_step:reg_step+1,:,:],
                                                                  noise_pred[:,:,reg_step:reg_step+1,:,:],torch.as_tensor(i).to(device_samp))
                xt[:,:,reg_step:reg_step+1,:,:]=xt_prim.clone()
                #xt[:,:,1:4,:,:]=normalize_std_channelwise(xt[:,:,1:4,:,:])
        
                # Save intermediate results
               
                    # ----- Latent visualization (directly from xt) -----
        #ims = torch.clamp(xt.detach(), -1., 1.).cpu()  # (B, C, T, H, W)
        print(i,"mean:",xt.mean(),"std:",xt.std())
        # If latents have 4 channels, use them directly (RGBA).
        # If they have 3 channels, add an alpha channel (zero) to form RGBA.
        # Otherwise fall back to taking the first 3 channels as RGB.
        

        ims_vis = xt.clone()
        
            
        rearranged = rearrange(ims_vis, "b c t h w -> (b t) c h w")
        # Scale from [-1,1] to [0,1] and clamp
        ims_final = torch.clamp((rearranged + 1) /2, 0., 1.)
        print(ims_final.shape)
        grid = make_grid(ims_final, nrow=5)
        img = torchvision.transforms.ToPILImage()(grid)
        img.save(os.path.join(path, f' latent x0_{reg_step}.png'))
        img.close()
    
        # ----- Decoded image (VAE output) -----
        latents = denormalize_latents( rearrange(ims_vis, "b c t h w -> (b t) c h w").detach(),Mean, Std) 
        ims_decoded = vae.decoder(latents.to(device_samp))
    
        ims_final_dec = torch.clamp((ims_decoded.detach().cpu() + 1)/2, 0., 1.)
        grid = make_grid(ims_final_dec, nrow=5)
        img = torchvision.transforms.ToPILImage()(grid)
        img.save(os.path.join(path, f' x0_{reg_step}.png'))
        img.close()
    return ims_vis



from torchvision.utils import make_grid
import os
import torch
import torchvision
from torchvision.utils import make_grid
from tqdm.notebook import tqdm
def sample_diffusion_autoreg2(model, scheduler, path, vae, xt, hops, base_mask=None,device_samp="cuda:1",stepmax=2,nrow=5,reward=None):
    Mean = torch.tensor([-0.2630,  0.1675,  0.1721]).to(device)
    Std  = torch.tensor([1.7330, 2.0115, 1.2182]).to(device)
    _, C, T, H, W = xt.shape   # C is now 4
    if not os.path.exists(path):
        os.mkdir(path)

    # Randomise middle frames (indices 1,2,3 if T=5)
    xt[:, :, 1:T-1, :, :] = torch.randn_like(xt)[:, :, 1:T-1, :, :]
    
    print(xt.shape)
    im_size = H  # assuming square images
    for reg_step in range(1,stepmax):
        
        for i in reversed(range(1000)):
            
            with torch.no_grad():
                #print(xt.shape,hops.shape,base_mask.shape)
                if torch.is_tensor(reward):
                    noise_pred = model(xt,torch.ones(xt.shape[0]).to(device_samp)*i,hops,reward,base_mask[reg_step-1:reg_step,:,:,:])
                else:
                    noise_pred = model(xt,torch.ones(xt.shape[0]).to(device_samp)*i,hops,base_mask[reg_step-1:reg_step,:,:,:])
                #noise_pred_evil = model(evil_xt,torch.ones(xt.shape[0]).to(device_samp)*i,hops,base_mask[reg_step-1:reg_step,:,:,:])
                xt_prim, x0_pred = scheduler.sample_prev_timestep(xt[:,:,reg_step:reg_step+1,:,:], noise_pred[:,:,reg_step:reg_step+1,:,:],torch.as_tensor(i).to(device_samp))
                xt[:,:,reg_step:reg_step+1,:,:]=xt_prim
                #xt[:,:,1:4,:,:]=normalize_std_channelwise(xt[:,:,1:4,:,:])
        
                # Save intermediate results
               
                    # ----- Latent visualization (directly from xt) -----
        #ims = torch.clamp(xt.detach(), -1., 1.).cpu()  # (B, C, T, H, W)
        print(i,"mean:",xt.mean(),"std:",xt.std())
        # If latents have 4 channels, use them directly (RGBA).
        # If they have 3 channels, add an alpha channel (zero) to form RGBA.
        # Otherwise fall back to taking the first 3 channels as RGB.
        

        ims_vis = xt.clone()
        
            
        rearranged = rearrange(ims_vis, "b c t h w -> (b t) c h w")
        # Scale from [-1,1] to [0,1] and clamp
        ims_final = torch.clamp((rearranged + 1) /2, 0., 1.)
        print(ims_final.shape)
        grid = make_grid(ims_final, nrow=nrow)
        img = torchvision.transforms.ToPILImage()(grid)
        img.save(os.path.join(path, f' latent x0_{reg_step}.png'))
        img.close()
    
        # ----- Decoded image (VAE output) -----
        latents = denormalize_latents( rearrange(ims_vis, "b c t h w -> (b t) c h w").detach(),Mean, Std) 
        ims_decoded = vae.decoder(latents.to(device_samp))
    
        ims_final_dec = torch.clamp((ims_decoded.detach().cpu() + 1)/2, 0., 1.)
        grid = make_grid(ims_final_dec, nrow=nrow)
        img = torchvision.transforms.ToPILImage()(grid)
        img.save(os.path.join(path, f' x0_{reg_step}.png'))
        img.close()
    return ims_vis




import math
import torch
import matplotlib.pyplot as plt

def plt_sequence_L(data_point):
    """
    data_point: torch.Tensor of shape (B, C, T, H, W)
                Values expected in [0, 1] (will be clamped).
    """
    data_point = torch.clamp(data_point, min=0.0, max=1.0)
    B, C, T, H, W = data_point.shape

    if T > 1:
        # Create a subplot grid: B rows (sequences) × T columns (time steps)
        fig, axes = plt.subplots(B, T, figsize=(T * 2, B * 2))
        # Make axes always 2D for uniform indexing
        if B == 1:
            axes = axes.reshape(1, -1)
        if T == 1:
            axes = axes.reshape(-1, 1)

        for i in range(B):          # sequence index
            for j in range(T):      # time step
                # Extract frame: shape (C, H, W)
                frame = data_point[i, :, j, :, :].detach().cpu()
                if C == 1:
                    # Grayscale: squeeze channel dim → (H, W)
                    img = frame.squeeze(0).numpy()
                    axes[i, j].imshow(img, cmap='gray', vmin=0, vmax=1)
                elif C == 3:
                    # RGB: permute to (H, W, C)
                    img = frame.permute(1, 2, 0).numpy()
                    axes[i, j].imshow(img, vmin=0, vmax=1)
                else:
                    raise ValueError(f"Unsupported number of channels: {C}")
                axes[i, j].axis('off')
        plt.tight_layout()
        plt.show()

    else:   # T == 1: only one frame per sequence → show as still images
        # Shape becomes (B, C, H, W) after squeezing T
        imgs = data_point.squeeze(2).detach().cpu()   # (B, C, H, W)

        if B == 1:
            # Single image
            img = imgs[0]  # (C, H, W)
            if C == 1:
                img = img.squeeze(0).numpy()
                plt.imshow(img, cmap='gray', vmin=0, vmax=1)
            else:
                img = img.permute(1, 2, 0).numpy()
                plt.imshow(img, vmin=0, vmax=1)
            plt.axis('off')
            plt.show()
        else:
            # Grid of still images
            cols = int(math.sqrt(B))
            rows = math.ceil(B / cols)
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
            axes = axes.flatten()
            for idx in range(B):
                img = imgs[idx]  # (C, H, W)
                if C == 1:
                    img_show = img.squeeze(0).numpy()
                    axes[idx].imshow(img_show, cmap='gray', vmin=0, vmax=1)
                else:
                    img_show = img.permute(1, 2, 0).numpy()
                    axes[idx].imshow(img_show, vmin=0, vmax=1)
                axes[idx].axis('off')
            # Hide unused subplots
            for idx in range(B, len(axes)):
                axes[idx].axis('off')
            plt.tight_layout()
            plt.show()