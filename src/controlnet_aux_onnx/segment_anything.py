import numpy as np

from .detector import Detector


class SamDetector(Detector):
    def __init__(self, model_dir="./models", providers=None, provider_options=None, sess_options=None):
        super().__init__("sam_decoder",
                         model_dir=model_dir,
                         providers=providers,
                         provider_options=provider_options,
                         sess_options=sess_options)
        self.encoder_name = "sam_encoder"
        self.postprocessor_name = "sam_postprocessor"
        self.models[self.encoder_name] = self._load_model(self.encoder_name, model_dir, providers, provider_options,
                                                          sess_options)
        self.models[self.postprocessor_name] = self._load_model(self.postprocessor_name, model_dir, providers,
                                                                provider_options,
                                                                sess_options)


    def _infer(self, models, model_name, input_data, **kwargs):
        points_per_side = kwargs.get("points_per_side", 32)
        max_workers = kwargs.get("thread_max_workers", 4)

        preprocessor, pre_input_names, pre_output_names = models[self.encoder_name]
        session, input_names, output_names = models[model_name]
        postprocessor, post_input_names, post_output_names = models[self.postprocessor_name]

        (image_embeddings, point_coords,
         input_size, original_size) = preprocessor.run(pre_output_names,
                                                       {pre_input_names[0]: input_data,
                                                        pre_input_names[1]: np.array([points_per_side])})

        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            try:
                parallel_results = []
                futures = [
                    ex.submit(decode,
                              point=point,
                              session=session,
                              input_names=input_names,
                              image_embeddings=image_embeddings,
                              input_size=input_size,
                              original_size=original_size) for point in point_coords
                ]
                for future in as_completed(futures):
                    parallel_results.append(future.result())
            except KeyboardInterrupt:
                print("\nKeyboardInterrupt received — stopping immediately...")
                ex.shutdown(wait=True, cancel_futures=True)
                raise

        masks = []
        scores = []
        for mask, score in parallel_results:
            if len(mask) > 0:
                masks.append(mask)
                scores.append(score)

        masks = np.concatenate(masks)
        scores = np.concatenate(scores)

        # print("seg len: ", len(segmentations))
        # colors = color_palette(len(segmentations), seed)
        # np.random.seed(seed)
        # show_anns(segmentations)
        output = postprocessor.run(post_output_names, {post_input_names[0]: masks,
                                                       post_input_names[1]: scores,
                                                       # post_input_names[2]: colors,
                                                       })[0]


        return output

def color_palette(palette_size, seed):
    # from numpy.random import default_rng

    # rng = default_rng(seed=seed)
    # return [[rng.integers(0, 255), rng.integers(0, 255), rng.integers(0, 255)] for i in range(palette_size)]

    np.random.seed(seed)
    return [[np.random.randint(255, dtype=np.uint8), np.random.randint(255, dtype=np.uint8), np.random.randint(255, dtype=np.uint8)] for i in range(palette_size)]

def decode(point, session, input_names, image_embeddings, input_size, original_size):
    onnx_input = {input_names[0]: image_embeddings,
                  input_names[1]: [[point]],
                  input_names[2]: input_size,
                  input_names[3]: original_size
                  }
    masks, scores = session.run(None, onnx_input)
    return masks, scores

def show_anns(anns):
    from PIL import Image
    if len(anns) == 0:
        return
    sorted_anns = anns
    h, w =  anns[0].shape
    final_img = Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8), mode="RGB")
    for ann in sorted_anns:
        m = ann
        img = np.empty((m.shape[0], m.shape[1], 3), dtype=np.uint8)
        for i in range(3):
            img[:,:,i] = np.random.randint(255, dtype=np.uint8)
        final_img.paste(Image.fromarray(img, mode="RGB"), (0, 0), Image.fromarray(np.uint8(m*255)))

    final_img.save("final.png")
