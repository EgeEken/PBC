# Probabilistic Brush Compression (PBC)

An unconventional lossy image compression algorithm I designed. It started by compressing image data as a series of approved "brush stroke" instructions. The core idea relied on carrying many pixels worth of data per stroke while also using less than 1 byte per stroke, effectively saving a lot of space over the uncompressed RGB image which would otherwise use 3 bytes per pixel. The project has evolved *a lot* since then, as the algorithm became more optimized, it became more and more loose what we defined as "brush".


### Current latest version: V4.1
### Demo deployed on [Hugging Face Spaces](https://egeeken-pbc.hf.space/)
<img width="1004" height="527" alt="image" src="https://github.com/user-attachments/assets/d22e2dde-6e22-40eb-8544-dc65c8a8a681" />

---
# V4.1 Demonstration
---

### Comparison to JPEG
MUCH better rate distortion, roughly identical speed
<img width="1132" height="463" alt="image" src="https://github.com/user-attachments/assets/0ce00e54-13b6-4024-97af-eff77d3f3bdc" />

### Comparison to WebP
Better rate distortion, much better speed
<img width="1131" height="467" alt="image" src="https://github.com/user-attachments/assets/fab4b3e8-a9c7-44ab-9c06-62cf03c9dfa3" />

### Comparison to JPEG XL
Slightly better rate distortion, MUCH better speed
<img width="1133" height="461" alt="image" src="https://github.com/user-attachments/assets/bcaac028-3e84-4abb-9e77-b7913426a143" />

### Comparison to AVIF
Similar rate distortion, MUCH better speed
<img width="1124" height="462" alt="image" src="https://github.com/user-attachments/assets/eb2e6d33-c8e8-44d2-b0ad-dedea637636b" />

### Comparison to PULSE (learned codec representative, 2026 Microsoft)
Slightly worse rate distortion, MUCH, **MUCH** better speed
<img width="1130" height="464" alt="image" src="https://github.com/user-attachments/assets/55339fb5-12b7-4b11-a9ee-7d6c87416cea" />


---
# Development / Version History
---

## V0.0 (proof of concept)

This was the proof of concept for the idea i had in my mind, i was disappointed to see such terrible results but the very fact that it worked at all was proof enough for me to continue improving it.

<img alt="V0 0 proof of concept" src="https://github.com/user-attachments/assets/543bc587-084e-4241-9272-838225bc9fbb"  width="30%" />

And after tweaking the structure a little, adding some of the base features that would later become the V1.0 model, i was able to make it reach this:

<img alt="V0 1 better proof of concept" src="https://github.com/user-attachments/assets/6ecfbd5b-28db-46ae-8a27-8483407c08d8"  width="30%" />

Still not good at all, but at this point i knew i was onto something, and later the project kept evolving:

<img width="873" height="158" alt="image" src="https://github.com/user-attachments/assets/8075f821-9892-4349-9da6-d740de61bbd8" />




## V1.0

This is the first released version, it works by taking in an image, a size list, a multiplier list, and generating random positions to place "brush strokes" on, and then checking every combination of size and multipliers from the lists to find the best attributes for that specific spot, then encoding them as the indexes for the used size and multipliers. 

<img src="https://github.com/EgeEken/PBC/assets/96302110/60513a43-f5ab-43e2-93c3-2011c1b61349" alt="Demonstration" width="40%" />
<img src="https://github.com/EgeEken/PBC/assets/96302110/f582782f-4ae4-4790-95da-9f4c81dac18e" alt="Demonstration" width="40%" />

---

## V2.0

In this version the biggest difference is in the encoding speed, i achieved a great deal of optimization by using a function to find the best multiplier instead of checking each individual combination. And also by dividing each brush stroke into 4 quadrants, and saving the multipliers of each. This way every seed gets used, so there is no need to signify spaces/strokes like in V1.0, this allows for linear time complexity (O(n), as opposed to the exponential O(n^2) in V1.0).

<img src="https://github.com/EgeEken/PBC/assets/96302110/a230e39b-63d4-49c1-bf73-890c81a15fa4" alt="Demonstration" width="40%" />
<img src="https://github.com/EgeEken/PBC/assets/96302110/0ce1bb10-62c7-4f18-a00f-4c69216587ab" alt="Demonstration" width="40%" />


I also made a gradio demo for the compressor, where it is much easier and faster to test out different parameters before using the dedicated encoder to compress into a file.


<img src="https://github.com/EgeEken/PBC/assets/96302110/79f04588-a7a9-44db-8962-4d924c68a7b7" alt="gradio_demo" width="50%" />

---

## V2.1

This is essentially the same model as V2.0 but with a good amount of extra options that allow further customization in encoding. Such as the starting color options, cutoff value, and a bunch of new features to the gradio interface, which is also now hosted 24/7 on [Hugging Face Spaces/PBC_V2.1](https://huggingface.co/spaces/EgeEken/PBC_V2.1)

<img src="https://github.com/EgeEken/EgeEken/assets/96302110/da61d3e8-434b-4679-925d-987f19d41771" alt="Demonstration" width="70%" />

Another thing i added later is custom size functions, for this i had help from a friend who studied more maths than i did, but essentially it is a function that allows for gradual transition from linear to sigmoid functions, with only 16 additional bits of info required for a lot of customization. The difference is pretty subtle, but worth the effort in my opinion, the difference is visible at the same rate of compression between a linear size function and a custom finetuned one.

<img src="https://github.com/EgeEken/PBC/assets/96302110/aed58c72-dbb5-475b-befe-8d986b8d2ae0" alt="Demonstration" width="30%" />
<img src="https://github.com/EgeEken/PBC/assets/96302110/2982d7ad-c97e-487c-836b-d3c516dbb315" alt="Demonstration" width="60%" />

### V2.1 compared to JPG at an equal rate of compression: 
<img src="https://github.com/EgeEken/PBC/assets/96302110/c5b012e3-3008-4132-876b-5abdcdec9cd2" alt="Demonstration" width="40%" />

---

## V2.2

### Huge upgrade to the algorithm, code refactored, features added, quality improved, massively optimized, runtime reduced
Comparison of V2.1 and V2.2 default settings on the same image, same stroke count (40000), same file size / compression rate (17x) as of 06/12/2025

<img src="https://github.com/user-attachments/assets/7f3af6b4-6dca-4163-b80d-811ab887e242" alt="Demonstration" width="40%" />
<img src="https://github.com/user-attachments/assets/3175abfe-1dfc-456c-87bd-efcd746ede39" alt="Demonstration" width="40%" />

For some upgrades to V2.1, i had some ideas, but also wanted to do some analysis on how the algorithm functions as is, to maybe get ideas on how to improve it. I conducted a ton of experiments, finetuning parameters, observing the compression process to see points of weakness, eventually settled on these default parameters which worked pretty well on my experiment set. Also massive optimizations after refactoring the whole code using the Numba library and more appropriate data types.

---

## V2.3

### Big upgrade to the compression quality with very little cost to compression rate
After V2.2, i realised there is a lot of value to be gained from simple downsample layers before starting the brush strokes process. This simple change had a huge effect on output quality.

<img width="950" height="522" alt="image" src="https://github.com/user-attachments/assets/810dfe9c-5576-47bf-adb0-caf3ea1efb63" />

Just by starting with a 16x downsampled layer of the original image, instead of a single starting color canvas, despite compensating for the added bits from the uncompressed downsampled layer by reducing stroke count, we can halve the MSE loss while maintaining the compression rate. This is the main idea V2.3 is built on.

At pre-release V2.3 had already passed a very important milestone, which is that it can achieve better MSE loss at an equal/higher rate of compression compared to JPEG, which is the standard algorithm for lossy image compression:

### JPEG | 171x Compression | 209 MSE Loss 
<img width="1224" height="918" alt="EGE_JPG_MILESTONE171x209-small" src="https://github.com/user-attachments/assets/8af3309f-5185-4e7c-98cf-fa1b97713fd4" />

### PBC V2.3 Preview | 174x Compression | 164 MSE Loss
<img width="1224" height="918" alt="EGE_V2_3_MILESTONE174x164-small" src="https://github.com/user-attachments/assets/b8a62ef9-f611-45a5-96f4-4b84036ee8ff" />

After some more parameter finetuning and stabilization, V2.3 is consistently better than JPEG at the ultra high compression space (below 10% in JPEG's quality setting) in any image over 4 MP in resolution.

<img width="5370" height="1598" alt="image" src="https://github.com/user-attachments/assets/9c0d29b1-e1f0-4e89-9a41-ecb680cb49ac" />

<img width="4623" height="1779" alt="image" src="https://github.com/user-attachments/assets/6eb7a5ed-1503-4454-86ff-4a6591f907e5" />

<img width="4388" height="1779" alt="image" src="https://github.com/user-attachments/assets/25488ff8-63d9-4c4b-983e-1c9b8cfa1a38" />

---

## V2.4

### Optimization and refactoring update, as well as a new fancy demo website. And some hyperparameter tuning tools and research.
The codebase had gotten messy over the course of like a year of adding new features and testing stuff, so i started fromn scratch to rebuild 2.3 and make some optimizations along the way. Quality-wise nothing has changed between V2.3 and V2.4, but encode and decode speeds have been increased around 20-50%.

<img width="630" height="470" alt="image" src="https://github.com/user-attachments/assets/c5a49f78-4ce9-4399-ad8c-f7dee116da33" />

<img width="630" height="470" alt="image" src="https://github.com/user-attachments/assets/af63b41d-306e-4e7e-871f-a00e935f779b" />

---

## V3.0

### Complete algorithm overhaul, masssive gains in quality, compression and speed. 

Changed the guided random placements of PBC2 into a grid-patch system that eliminates residual error one patch at a time. Maximizing quality gained per bit added using a search algorithm. Parts of the search algorithm are then distilled into a supervised tiny neural network, which is then placed in a RL training environment to maximize its efficiency further.

### Quality and Compression

PBC3.0 achieves much higher quality than PBC2.4, at even smaller file sizes. The quality ceiling has been raised massively, although there still is one, lossless encoding is not yet available (Intended feature for 3.1 or maybe 3.2 depending on the rate of progress)

<img width="563" height="310" alt="image" src="https://github.com/user-attachments/assets/b2c6c110-90d4-4d65-b777-23ea55b4683c" />
<img width="563" alt="pbc24-vs-pbc30" src="https://github.com/user-attachments/assets/43ae730e-bb3b-4f0c-b896-b3de3f97c126" />



PBC3.0 now very favorably compares to JPEG's higher compression settings, especially at higher resolutions. Achieving many times better compression while also conserving more quality.

7 times smaller, 5 times better quality:

<img width="1229" height="552" alt="image" src="https://github.com/user-attachments/assets/8ea8ab83-03ad-4488-baa4-6f1029625fcf" />

10 times smaller, 6 times better quality:

<img width="1220" height="555" alt="image" src="https://github.com/user-attachments/assets/8ee12fce-0718-49ea-83a8-eb7b792743da" />

50 times smaller, still better quality:

<img width="629" height="524" alt="image" src="https://github.com/user-attachments/assets/35c0779b-aa88-48aa-9b76-ed38941590a6" />



Rate distortion chart comparing PBC3.0 (red) to JPEG (blue) for 12 MP images. While the quality ceiling is still a problem to tackle, on the extreme compression space PBC completely dominates.

<img width="1201" height="524" alt="image" src="https://github.com/user-attachments/assets/f1464b74-057f-42a9-aad1-5c4bd7e548b0" />


Rate distortion chart comparing PBC3.0 to various state of the art image compression codecs. While the state of the art for lossy compression is still far ahead of PBC, the gap has closed up much more compared to PBC2.4, and more improvements are still on the way.

<img width="1199" height="526" alt="image" src="https://github.com/user-attachments/assets/94f5cec5-a7de-4f41-b812-92a60514af8d" />


### Speed

PBC3.0 architecture is much more efficient than 2.4, achieving much better speed. In it's current state, coded in python, single threaded, it's already comparable to the state of the art image codecs, encoding faster than AVIF and JPEG XL.

<img height="300" alt="image" src="https://github.com/user-attachments/assets/ddecb843-5ebc-4257-bf1b-5207a8a4aafd" />


Outliers (JXL encoding under q3, avif over q90, and JPEG2000 decoding over q70 are *incredibly* slow) removed, PBC3 remains competitive

<img height="300" alt="image" src="https://github.com/user-attachments/assets/dd1b89a2-c7c7-4ac7-9bb7-b94eb6094dcf" />


## V3.1

### Proper entropy coding and a bunch of optimizations, leading to significantly better bitrates, encode and decode speeds with no RD cost

### Local Benchmark Improvement Results

<img width="7170" height="1601" alt="comparison_5panel" src="https://github.com/user-attachments/assets/21daab09-5e6b-4ee1-94ec-dfbc772dd076" />

### HF Space Allocated Free CPU Speed Benchmark Results

All samples:

<img width="1008" height="290" alt="image" src="https://github.com/user-attachments/assets/ad7a3258-ff17-4655-b530-93f0620f1229" />

Only samples over 12 MP:

<img width="997" height="296" alt="image" src="https://github.com/user-attachments/assets/dc8decb9-6c55-43d5-bfe5-da6219afe276" />

PBC in this benchmark is currently the fastest encoding and fastest decoding non-jpeg codec.

## V4.0

### Another core algorithm overhaul, now we Also ported to C++, with some significant SIMD optimizations, massive speed gains from that too.

### RD gains over 3.1

<img width="981" height="350" alt="image" src="https://github.com/user-attachments/assets/c9242b77-7d9d-40cd-ae48-3c93d2c72cce" />

I'm happy to announce the quality ceiling has finally been breached, no longer am i bound to say beats JPEG "in extreme compression rates", now it just beats JPEG.

### Speed gains over 3.1

<img width="985" height="290" alt="image" src="https://github.com/user-attachments/assets/5078d88d-0a80-4af6-8d6e-911969be15b9" />

4x faster encoding ON TOP of all those massive RD gains, while keeping decode about the same.

### Comparison to other conventional codecs 

<img width="983" height="339" alt="image" src="https://github.com/user-attachments/assets/18ef066a-efc2-4955-952f-c6eff0d3ca22" />

<img width="1011" height="293" alt="image" src="https://github.com/user-attachments/assets/bcd1289d-260d-4aa1-99bc-d3eb340d6af8" />

Essentially getting JPEG speeds with WebP RD, i'm very happy with how this turned out.

## V4.1

### One day later, a much more optimized version of V4.0.

### Dedicated lossless compression mode

<img width="887" height="318" alt="image" src="https://github.com/user-attachments/assets/216cf297-3ba3-491b-911c-009d3606b741" />

PBC4.0 Q100 was already near-lossless, but now PBC4.1 Q100 is guaranteed to be lossless. PBC4.1 is among the best lossless image codecs in the world right now. It encodes at similar rates to the best JPEG XL lossless modes, but over 100 times faster.

### 4x encode *and* decode speedups

<img width="905" height="529" alt="image" src="https://github.com/user-attachments/assets/9b2335d3-908d-4d32-8f20-cca4853e8402" />


4.1 now gets you JPEG speeds with WebP+ performance, arguably one of the best lossy image codecs in the world right now as well.


### 
