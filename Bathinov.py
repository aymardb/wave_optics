import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# get the mask from a png image and normalize
mask = np.array(Image.open("Bathinov.png").convert("L"))
mask = mask / 255

# mesh 2d pour définir le plan pupille de sortie
N = mask.shape[0]
x = np.linspace(-1, 1, N)
X, Y = np.meshgrid(x, x)

# defocus = Z4 sur la phase
alpha = -20.0
phase = np.exp(1j * alpha * (X**2 + Y**2))

# font d'onde sur la pupille de sortie
E = mask * phase

# front d'onde en plan focal (= Transforme de Fourier)
U = np.fft.fftshift(np.fft.fft2(E))

# intensite mesuree au detecteur
I = np.abs(U) ** 2

# plot
plt.figure()
plt.imshow(mask)
plt.figure()
plt.imshow(np.log(I + 1), cmap="inferno")
plt.title(f"defocus = {alpha}")
plt.axis("off")
plt.show()
