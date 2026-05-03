import cv2
import numpy as np

#How Laplacian works: The Laplacian operator is a second-order derivative operator that highlights regions of rapid intensity change in an image. In the context of blur detection, a blurry image will have a lower variance in its Laplacian compared to a sharp image.
#Example: If you have a sharp image, the variance of the Laplacian will be high because there are many edges and details. In contrast, a blurry image will have fewer edges and details, resulting in a lower variance of the Laplacian. By setting a threshold, you can classify images as blurry or not based on this variance.


def is_blurry(image, threshold=50):
    """
    Determines if an image is blurry using the variance of the Laplacian.

    Parameters:
    - image: The input image (as a NumPy array).
    - threshold: The variance threshold below which the image is considered blurry.

    Returns:
    - True if the image is blurry, False otherwise.
    """

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Compute the Laplacian of the image and then return the variance
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # If the variance is below the threshold, the image is considered blurry
    return laplacian_var < threshold
