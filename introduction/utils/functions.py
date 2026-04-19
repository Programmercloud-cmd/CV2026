import numpy as np
from typing import List, Tuple
import cv2
import os

t_image_list = List[np.array]
t_str_list = List[str]
t_image_triplet = Tuple[np.array, np.array, np.array]


def show_images(images: t_image_list, names: t_str_list) -> None:
    """Shows one or more images at once.

    Displaying a single image can be done by putting it in a list.

    Args:
        images: A list of numpy arrays in opencv format [HxW] or [HxWxC]
        names: A list of strings that will appear as the window titles for each image

    Returns:
        None
    """
    while True:
        for i in range(0, len(images)):
            cv2.imshow(names[i], images[i])
        if cv2.waitKey(delay=0):
            break

def save_images(images: t_image_list, filenames: t_str_list, **kwargs) -> None:
    """Saves one or more images at once.

    Saving a single image can be done by putting it in a list.

    Args:
        images: A list of numpy arrays in opencv format [HxW] or [HxWxC]
        filenames: A list of strings where each respective file will be created

    Returns:
        None
    """
    for i in range(0, len(images)):
        cv2.imwrite(filename=filenames[i], img=images[i])


def scale_down(image: np.array) -> np.array:
    """Returns an image half the size of the original.

    Args:
        image: A numpy array with an opencv image

    Returns:
        A numpy array with an opencv image half the size of the original image
    """
    return cv2.resize(src=image, dsize=None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    

def separate_channels(colored_image: np.array) -> t_image_triplet:
    """Takes an BGR color image and splits it three images.

    Args:
        colored_image: an numpy array sized [HxWxC] where the channels are in BGR (Blue, Green, Red) order

    Returns:
        A tuple with three BGR images the first one containing only the Blue channel active, the second one only the
        green, and the third one only the red.
    """
    print(np.shape(colored_image))
    blue_img = colored_image.copy()
    blue_img[:,:,[1,2]] = 0
    green_img = colored_image.copy()
    green_img[:,:,[0,2]] = 0
    red_img = colored_image.copy()
    red_img[:,:,[0,1]] = 0
    return blue_img, green_img, red_img

