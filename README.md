"#Exploring, evaluating and hardware accelerating the Paligemma Visual-Language Model using C++, TensorRT, ONNX Runtime and hardware vectorization" 


##  1. Functional & Behavioral Evaluation
The model was tested for a variety of prompts before the fine-tuning stage. The principle language paradigms were covered:
* **Caption (`caption` / `caption en`):** Generating descriptive text for a given image.
* **Detailed Description (`detdesc`):** Generating rich, extended descriptions.
* **Object Detection (`detect <class_name>`):** Locating specific objects inside the image.

  



  Standard results   


<img width="751" height="381" alt="image" src="https://github.com/user-attachments/assets/23f3490c-5c4e-426c-9e54-291ed9cb9638" />
<img width="826" height="316" alt="image" src="https://github.com/user-attachments/assets/41236c50-3738-4e88-8368-fbf5bd0d0f6f" />

The model shows a fine contextual understanding, but its zero-shot responses can feel quite unpredictable.


##  2. Model Limitations

1. **Generation Style Instability:** The model struggles to maintain a consistent objective tone. It frequently alternates between literal descriptions and subjective narratives influenced heavily by its training data (e.g., turning a simple caption prompt into a storytelling sentence).
   
2. **Environmental Sensitivity:** Strong atmospheric or background disturbances (like fog) easily hijack the model's attention. Instead of focusing on the core objects, it gets distracted by the weather elements:
   <img width="775" height="335" alt="image" src="https://github.com/user-attachments/assets/c81025da-a41f-44a1-9bfa-bba3efa06ffb" />

   
  Results for the image above   


  
<img width="825" height="288" alt="image" src="https://github.com/user-attachments/assets/24a1010c-2db1-4e65-a9f0-851b18abac33" />


##  3. Fine-Tuning Results
After running a targeted fine-tuning process specifically for the **`caption en`** prompt, the outputs became significantly cleaner, more accurate, and concise:
<img width="940" height="472" alt="image" src="https://github.com/user-attachments/assets/6c274a0f-fa32-46ae-be67-1e5a48653747" />

* `Caption en: a street scene with a road sign, traffic light, sidewalk, bicycle lane, building, car.`

 <img width="940" height="468" alt="image" src="https://github.com/user-attachments/assets/19e6dcbb-b8c4-4314-be07-68b0da901fce" />

* `Caption en: a street scene with 1 traffic light, 2 cars, road sign, building, sky.`

* ##  4. Hardware Optimization Journey (LibTorch, CUDA, TensorRT & ONNX)

PaliGemma is a massive model containing billions of parameters (each taking 4 bytes), which makes running it locally on consumer hardware a difficult stage in this project. Trying to load everything onto an NVIDIA GeForce RTX 3050 (which only has 6GB VRAM) initially threw out-of-memory errors like: 
*`Requested amount of GPU memory (11691155844 bytes) could not be allocated...`*

Optimization and C++ inference stages:
* **LibTorch (CPU):** Running the raw model entirely on the CPU took around 12 minutes per inference. 
* **CUDA (GPU):** Moving the computations directly to the GPU cut that down to 4 minutes.
* **The Hybrid Solution (TensorRT + ONNX):** 
  * I managed to fully export the **Vision Encoder + Projector** into **TensorRT** (`vision.engine`), achieving a very fast average latency.
  * For the decoder/LLM part, I could not fit everything on my 6GB VRAM. I tried splitting the instructions to offload heavy calculations to the system RAM, but ran into resource walls. 
  * The final solution was exporting the text decoder into **ONNX format**, creating a hybrid setup where weights stay on system RAM and stream to the GPU as needed during inference. This made the execution run for 1-2 minutes.

  * ##  5. SIMD Hardware Optimization
 


    I implemented SIMD hardware optimization, which allows the CPU to perform the same instruction on multiple data points simultaneously. This accelerates the preprocessing and postprocessing phases, resulting in a running time of approximately 50 seconds.

    * ##  6. Paligemma and Segformer pipeline
   
  A hybrid pipeline combines object detection and semantic segmentation in order to highlight the objects of interest.
  The Paligemma model performs object detection based on a text prompt (e.g., "detect car"). It outputs the bounding box coordinates for the target object. A pre-trained SegFormer model processes the entire image to generate a high-resolution semantic mask for all classes.

  <img width="940" height="518" alt="image" src="https://github.com/user-attachments/assets/4a5c3d2c-ba40-40b5-a1f1-8766ca72b6a9" />



  The PaliGemma model is currently in an intermediate training stage and is not yet fully optimized for precise detection tasks. Fine-tuning the model for this specific objective is required for production-grade accuracy. However, this implementation successfully validates the end-to-end integration

