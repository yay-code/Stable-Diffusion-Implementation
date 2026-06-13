import torch 
from torch import nn
from torch.nn import function as F 

from attention import self_attention 


class vae_attention_block(nn.Module): 
    def __init___(self,channels: int): 
        super().__init__()
        self.groupnorm = nn.GroupNorm(32, channels)
        self.attention = SelfAttention(1,channels)
    
    def forward(self, x:torch.Tensor) -> torch.Tensor: 
        residue = x 
        n,c,h,w = x.shape 
        x = x.view(n,c,h*w) 
        x = x.transpose(-1,-2) 

        x = self.attention(x) #here the shape remains the same 
        x = x.transpose(-1,-2) 
        x = x.view((n,c,h,w))
        x += residue 

        return x



class vae_residual_block(nn.Module): 
    def __init__(self, in_channels, out_channels): 
        super().__init__()
        self.groupnorm_1 = nn.GroupNorm(32, in_channels)
        self.conv_1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1) 

        self.groupnorm_2 = nn.GroupNorm(32,out_channels)
        self.conv_2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1)

        if in_channels == out_channels: 
            self.residual_layer = nn.Conv2d(in_chnanels, out_channels, kernel_size = 1, padding = 0)

    

    def forward(self, x:torch.Tensor) -> torch.Tensor: 
        residue = x
        x = self.groupnorm_1(x)
        x = F.silu(x)
        x = self.conv1(x) 
        x = self.groupnorm_2(x) 
        x = F.silu(x) 
        x = self.conv_2(x) 
        return x + self.residual_layer(residue)


class vae_decoder(nn.Sequential): 

    def __init__(self): 
        super().__init__(
            nn.Conv2d(4,4,kernel_size = 1, padding = 0),
            nn.Conv2d(4,512,kernel_size = 3, padding = 1), 

            vae_residual_block(512,512), 
            vae_attention_block(512), 
            vae_residual_block(512,512),
            vae_residual_block(512,512),
            vae_residual_block(512,512), 
            vae_residual_block(512,512), 

            nn.Upsample(scale_factor =2), #replicate each of the pixel along each direction 
            nn.Conv2d(512, kernel_size =3 , padding = 1), 

            vae_residual_block(512,512), 
            vae_residual_block(512,512),
            vae_residual_block(512,512), 
            nn.Upsample(scale_factor = 2),

            nn.Conv2d(512,512,kernel_sie = 3, padding = 1),
            vae_residual_block(512,256),
            vae_residual_block(256,256),
            vae_residual_block(256,256), 

            nn.Upsample(scale_factor = 2),
            nn.Conv2d(256,256, kernel_size = 3, padding = 1),

            vae_residual_block(256,128), 
            vae_residual_block(128,128),
            vae_residual_block(128,128),

            nn.GroupNorm(32,128),

            nn.SiLU(),

            nn.Conv2d(128, 3, kernel_size = 3, padding = 1)
            

        )
    
    def forward(self, x :torch.Tensor) -> torch.Tensor:
        #here the input of the decoder is the same dimension as the one that we left in the encoder 
        x /= 0.182215 

        for module in self: 
            x = module(x) 

        return x