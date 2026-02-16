from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
import math
import torch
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
