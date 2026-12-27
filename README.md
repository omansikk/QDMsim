# QDMsim
This is a toy version of an end-to-end quantum diamond (magnetic) microscopy pipeline (QD(M)M), which does the following:

## 1. layout.py and generate.py generate simple layouts (with short and open circuits) 
This one will probably be switched to one based on real open-access circuits in the near future, and will likely include shift, rotation, and scale variance.

<img width="400" alt="1_layout" src="https://github.com/user-attachments/assets/b9d13038-7bdf-40ec-a386-bf9f24385ace" />

## 2. current.py computes the current flowing in the circuit
Each pixel is an node in a resistor network, with neighboring pixels joined by conductances from the sheet resistance. Voltages are fixed at the edges, and the currents are solved from Kirchoff's laws. The current $J = (\partial g/ \partial y, -\partial g/\partial x)$ is written as the stream function $g$ at each pixel.

<img width="400"  alt="2_current" src="https://github.com/user-attachments/assets/aabc5295-c55a-4ad5-aefc-9b4e80869d02" />

## 3. field.py and simulate compute the magnetic field from the current
Fourier-space Biot-Savart at standoff $d$:
$$
B_z(\mathbf k) = \frac{\mu_0}{2} k e^{-k d} g(\mathbf k), B_x = -\frac{i k_x}{k} B_z, B_y = -\frac{i k_y}{k} B_z,
$$
which should be accurate enough, at least for the toy layouts. Noise is the limiting factor.

<img width="400" alt="3_field_Bz" src="https://github.com/user-attachments/assets/1f7d4169-678b-4567-8a65-588e6cbf0625" />

## 4. instrument.py mimics the raw output of a QDM
Four NV axes, overlapping tiles, vignetting, gain error, tile offsets, sratches, and noise.

<img width="600"  alt="4_instrument_raw" src="https://github.com/user-attachments/assets/b34eb25f-3611-4451-a812-d97fdc0047c6" />

## 5. processing.py handles the raw output
Flat-field correction, masking of junk data, least-squares offset corrections and blending, and constructs the magnetic field vector $(B_x, B_y, B_z)$ and its noise on each pixel.

<img width="600" alt="5_processed" src="https://github.com/user-attachments/assets/40ceb799-584b-4c60-a092-b157e3b6947e" />

## 6. reconstruct.py recovers the currents from the "measured" fields
Currently compares Fouriesr, Fourier-XY, Tikhonov, weighted least squares, total variation, and a layout prior (current only allowed on the metal of the layout).

<img width="600" alt="6_reconstructions" src="https://github.com/user-attachments/assets/aa22a06c-88c7-464b-9cab-a3aa882d8a0e" />

## 7. diagnose.py checks the recovered currents
Check 1: integrate currents and compare to design. Check 2: subtract design and measured magnetic fields and reconstruct a current to explain the difference.

<img width="600" alt="7_short" src="https://github.com/user-attachments/assets/d5e50a42-5b4a-45e8-b899-f4acf2e48092" />

## 8. thermal.py and ir.py simulate IR lock-in thermography
Heat generation, simulated noisy, blurry, and imperfectly aligned IR image. The misalignment handling will also be added to the magnetic field parts at some point.

<img width="600" alt="8_infrared" src="https://github.com/user-attachments/assets/55d77fcb-363b-4425-83f5-c1d1a3928b59" />

## 9. provenance.py records the methods
Everything above is additionally packaged with all the information (functions, package versions, inputs, etc.) needed to reproduce the outputs.

## More
The source additionally includes a stand-alone denoising and standoff uncertainty studies, and ML based methods, which I will test and write more details about once I get around to doing some maintenance on my GPU.

<img width="600" alt="9_denoising" src="https://github.com/user-attachments/assets/67c16f0b-c690-4f08-b869-f5a558bf63e5" />
