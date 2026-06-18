import os
import cv2 as cv
import re
import numpy as np
import matplotlib.pyplot as plt

# ==========================
# Settings
# ==========================
_n = 1
filename = f"Trace{_n}"

stereo_active = False

color_mode = True        # True = Farbe, False = Graustufen

desired_ids = [1, 2]

save_name = f"superimposed_{_n}.png"


# ==========================
# Helper function: Load images
# ==========================
def Dynamic_Scene():

    all_files = []

    for root, _, files in os.walk(filename):

        for f in files:

            if f.lower().endswith(
                ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
            ):

                all_files.append(
                    os.path.join(root, f)
                )


    all_files_sorted = sorted(
        all_files,
        key=lambda x: int(
            re.findall(
                r'(\d+)',
                os.path.basename(x)
            )[-1]
        )
        if re.findall(
            r'(\d+)',
            os.path.basename(x)
        )
        else -1
    )


    for path in all_files_sorted:


        img_id_matches = re.findall(
            r'(\d+)',
            os.path.basename(path)
        )


        if not img_id_matches:
            continue


        img_id = int(
            img_id_matches[-1]
        )


        if img_id not in desired_ids:
            continue



        if color_mode:

            img = cv.imread(
                path,
                cv.IMREAD_COLOR
            )

            if img is None:
                continue

            # OpenCV BGR -> RGB fuer matplotlib
            img = cv.cvtColor(
                img,
                cv.COLOR_BGR2RGB
            )


        else:

            img = cv.imread(
                path,
                cv.IMREAD_GRAYSCALE
            )

            if img is None:
                continue



        if stereo_active:


            if len(img.shape) == 2:

                h, w = img.shape
                img = img[:, :w // 2]


            else:

                h, w, c = img.shape
                img = img[:, :w // 2, :]


        yield img



# ==========================
# Fix different image sizes
# ==========================
def normalize_images(images):

    min_h = min(
        img.shape[0]
        for img in images
    )

    min_w = min(
        img.shape[1]
        for img in images
    )


    output = []


    for img in images:

        if len(img.shape) == 2:

            img = img[
                :min_h,
                :min_w
            ]

        else:

            img = img[
                :min_h,
                :min_w,
                :
            ]


        output.append(img)


    return output



# ==========================
# Superimposition
# ==========================
def superimposition(images):

    shift = 0

    N_si = images[0].astype(
        np.float32
    )


    for i in range(
        len(images)
    ):

        current = images[i].astype(
            np.float32
        )


        if i == 0:

            N_si = current


        elif i == 1:

            N_si = np.abs(
                np.abs(
                    np.maximum(
                        images[i-1],
                        current
                    )
                    -
                    np.minimum(
                        images[i-1],
                        current
                    )
                )
                -
                shift
            )


        else:

            N_si = (
                np.abs(
                    np.abs(
                        np.maximum(
                            images[i-1],
                            current
                        )
                        -
                        np.minimum(
                            images[i-1],
                            current
                        )
                    )
                    -
                    shift
                )
                +
                N_si
            )


    final_img = np.clip(
        N_si,
        0,
        255
    ).astype(np.uint8)


    return final_img



# ==========================
# Save
# ==========================
def save_image(result):

    if color_mode:

        img = cv.cvtColor(
            result,
            cv.COLOR_RGB2BGR
        )

    else:

        img = result


    cv.imwrite(
        save_name,
        img
    )


    print(
        "Saved:",
        save_name
    )



# ==========================
# Main
# ==========================
def main():

    images = list(
        Dynamic_Scene()
    )


    if not images:

        print(
            "No images found."
        )

        return


    images = normalize_images(
        images
    )


    result = superimposition(
        images
    )


    fig = plt.figure(
        figsize=(10, 8)
    )


    if color_mode:

        plt.imshow(
            result
        )

    else:

        plt.imshow(
            result,
            cmap="gray"
        )


    plt.title(
        "Superimposed Image"
    )

    plt.axis(
        "off"
    )



    saved = False


    def on_key(event):

        nonlocal saved

        if event.key == "s":

            save_image(
                result
            )

            saved = True


        elif event.key == "q":

            if not saved:
                save_image(result)

            plt.close()



    fig.canvas.mpl_connect(
        "key_press_event",
        on_key
    )


    print()
    print("Controls:")
    print("s = save")
    print("q = quit and save")
    print("close window = save")
    print()


    plt.show()



# ==========================
# Start
# ==========================
if __name__ == "__main__":
    main()
