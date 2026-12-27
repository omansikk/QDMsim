# QDMsim
This is a toy version of an end-to-end quantum diamond (magnetic) microscopy pipeline (QD(M)M), which does the following:

## 1. layout.py and generate.py generate simple layouts (with short and open circuits) 
This one will probably be switched to one based on real open-access circuits in the near future, and will likely include shift, rotation, and scale variance.

<img width="400" alt="1_layout" src="https://github.com/user-attachments/assets/c0ffdefc-56dc-4411-8fcf-cee269c7e365" />

## 2. current.py computes the current flowing in the circuit
Each pixel is an node in a resistor network, with neighboring pixels joined by conductances from the sheet resistance. Voltages are fixed at the edges, and the currents are solved from Kirchoff's laws. The current $J = (\partial g/ \partial y, -\partial g/\partial x)$ is written as the stream function $g$ at each pixel.

<img width="400"  alt="2_current" src="https://github.com/user-attachments/assets/484646f7-5730-40ca-8c1c-09b2aa5104ac" />

## 3. field.py and simulate compute the magnetic field from the current
Fourier-space Biot-Savart at standoff $d$:
$$
B_z(\mathbf k) = \frac{\mu_0}{2} k e^{-k d} g(\mathbf k), B_x = -\frac{i k_x}{k} B_z, B_y = -\frac{i k_y}{k} B_z,
$$
which should be accurate enough, at least for the toy layouts. Noise is the limiting factor.

<img width="400" alt="3_field_Bz" src="https://github.com/user-attachments/assets/0e30cf33-d6d1-40c2-9e19-c2725915e5d1"  />

## 4. instrument.py mimics the raw output of a QDM
Four NV axes, overlapping tiles, vignetting, gain error, tile offsets, sratches, and noise.

<img width="600"  alt="4_instrument_raw" src="https://github.com/user-attachments/assets/af9f299c-ba94-4c4f-b1ce-ea5d11c50896" />

## 5. processing.py handles the raw output
Flat-field correction, masking of junk data, least-squares offset corrections and blending, and constructs the magnetic field vector $(B_x, B_y, B_z)$ and its noise on each pixel.

<img width="600" alt="5_processed" src="https://github.com/user-attachments/assets/e3b6edef-a7c5-4384-88b5-2c9d14b51bfa" />

## 6. reconstruct.py recovers the currents from the "measured" fields
Currently compares Fouriesr, Fourier-XY, Tikhonov, weighted least squares, total variation, and a layout prior (current only allowed on the metal of the layout).

<img width="600" alt="6_reconstructions" src="https://github.com/user-attachments/assets/38e28508-3a72-4b7e-9a9c-adab93875a1c" />

## 7. diagnose.py checks the recovered currents
Check 1: integrate currents and compare to design. Check 2: subtract design and measured magnetic fields and reconstruct a current to explain the difference.

<img width="600" alt="7_short" src="https://github.com/user-attachments/assets/d9f60faa-2996-4701-bcda-033a137bfaa9" />

## 8. thermal.py and ir.py simulate IR lock-in thermography
Heat generation, simulated noisy, blurry, and imperfectly aligned IR image.

<img width="600" alt="8_infrared" src="https://github.com/user-attachments/assets/b0c41ee1-54ee-43cb-a3a1-e776f310cbdd" />

## 9. provenance.py records the methods
Everything above is additionally packaged with all the information (functions, package versions, inputs, etc.) needed to reproduce the outputs.

## More
The source additionally includes a stand-alone denoising and standoff uncertainty studies, and ML based methods, which I will test and write more details about once I get around to doing some maintenance on my GPU.

<img width="600" alt="9_denoising" src="https://github.com/user-attachments/assets/306ae3f2-b20f-41ff-9808-bd34b9b0c0a8"  />
