# PBL-CAS-03 — Raptor 3 vs Merlin 1D

**Thermodynamic Cycle & Propellant Pump Analysis Dashboard**

An interactive B.Tech Aerospace Engineering Thermodynamics PBL dashboard built with Python and Streamlit to compare the **SpaceX Raptor 3** (Full-Flow Staged-Combustion Cycle) and **Merlin 1D** (Gas-Generator Cycle) using simplified propulsion and turbopump shaft power equations.

---

## Important Scientific Disclaimer

- **Public Engine Specifications:** Only the reference thrust values (Raptor 3: `2,451,662.5 N`; Merlin 1D: `845,000 N`) represent public specifications.
- **Illustrative Engineering Assumptions:** Specific impulse (`Isp`), oxidizer-to-fuel ratio (`O/F`), propellant densities, pump pressure rises (`ΔP`), and pump efficiencies (`η_p`) are **illustrative engineering assumptions used for this academic model**, not verified SpaceX internal data.
- **Estimated Pump Shaft Power:** All pump power outputs represent simplified steady-state incompressible estimates (`P = m_dot * ΔP / (ρ * η_p)`), not published SpaceX turbopump measurements.
- **Specific Impulse vs. Efficiency:** Specific impulse (`Isp`) and effective exhaust velocity (`Ve = Isp * g0`) are measures of propellant utilization / impulse per unit propellant weight, **not** thermodynamic cycle thermal efficiency.

---

## Features

- **Interactive Engine Model Controls (Sidebar):** Independently adjust `Isp`, `O/F`, pump efficiency (`50%–95%`), fuel pump pressure rise, and oxidizer pump pressure rise (`10–60 MPa`) for both Raptor 3 and Merlin 1D, with a one-click **Reset to Baseline** button.
- **Four Poster-Ready Visuals:**
  1. **Simplified Conceptual Cycle Schematic** — Merlin 1D Gas-Generator vs Raptor 3 Full-Flow Staged-Combustion
  2. **Specific Impulse Comparison** (`s`)
  3. **Estimated Propellant Pump Shaft Power** (Stacked Fuel + Oxidizer MW)
  4. **Effective Exhaust Velocity Comparison** (`m/s`)
- **Supporting Engineering Analysis:**
  - Grouped propellant mass-flow rate comparison (`kg/s`)
  - Pump efficiency sensitivity curve (`50%` to `95%`, showing $P \propto 1/\eta$)
  - Pump pressure-rise sensitivity curve (`10 MPa` to `60 MPa`)
- **Structured Comparison Table:** Clearly separates public specifications, illustrative model inputs, and calculated outputs.
- **Exports:** Download CSV datasets and high-resolution PNG figures (via Plotly + Kaleido) directly from the dashboard, or save all poster PNGs into `outputs/`.

---

## Equations Used

With standard gravitational acceleration $g_0 = 9.80665\text{ m/s}^2$:

- **Effective Exhaust Velocity:**
  $$V_e = I_{sp} \cdot g_0 \quad [\text{m/s}]$$
- **Total Propellant Mass Flow:**
  $$\dot{m}_{\text{total}} = \frac{F}{I_{sp} \cdot g_0} \quad [\text{kg/s}]$$
- **Fuel & Oxidizer Mass Flows** (from $O/F = \dot{m}_{\text{ox}} / \dot{m}_{\text{fuel}}$):
  $$\dot{m}_{\text{fuel}} = \frac{\dot{m}_{\text{total}}}{1 + (O/F)}, \qquad \dot{m}_{\text{ox}} = \dot{m}_{\text{total}} - \dot{m}_{\text{fuel}} \quad [\text{kg/s}]$$
- **Estimated Pump Shaft Power** (converting $\Delta P$ from MPa to Pa via $\Delta P_{\text{Pa}} = \Delta P_{\text{MPa}} \times 10^6$ and $\eta_p$ as a decimal):
  $$P_{\text{pump}} = \frac{\dot{m} \cdot \Delta P_{\text{Pa}}}{\rho \cdot \eta_p} \quad [\text{W}], \qquad P_{\text{MW}} = \frac{P_{\text{pump}}}{10^6}$$

---

## Project Structure

```text
pbl_raptor_merlin_dashboard/
├── app.py
├── poster.py
├── requirements.txt
├── README.md
├── outputs/
└── poster_outputs/
```

---

## Installation & Running Locally (VS Code — Recommended)

1. Open the `pbl_raptor_merlin_dashboard` folder in **VS Code**.
2. Open a terminal in VS Code (`Ctrl + ~`) and create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment:

   **Windows (PowerShell / CMD):**
   ```powershell
   .venv\Scripts\activate
   ```

   **macOS / Linux:**
   ```bash
   source .venv/bin/activate
   ```

4. Install required Python packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Launch the Streamlit dashboard:

   ```bash
   streamlit run app.py
   ```

   Streamlit will start a local web server and automatically open the interactive dashboard in your default web browser (typically at `http://localhost:8501`).

---

## Generating the A0 Academic Poster

With the project environment active, run:

```bash
python poster.py
```

The separate generator recalculates and validates the baseline model values from `app.py` without modifying the Streamlit dashboard. It saves the A0 portrait PDF, a high-resolution PNG, and individual chart images in `poster_outputs/`. Replace the clearly marked reference placeholders on the poster with verified sources before submission.

---

## Running in Google Colab (Alternative)

Normal Streamlit is designed to run as a web application server rather than directly inside a standard Jupyter/Colab notebook cell. Local execution in **VS Code** (above) is strongly recommended.

If you still wish to run this dashboard from **Google Colab**, you can launch it via a public tunnel (such as `localtunnel`):

1. Upload `app.py` and `requirements.txt` to your Colab session (e.g., `/content/pbl_raptor_merlin_dashboard/`).
2. Install dependencies in a Colab cell:
   ```python
   !pip install -r requirements.txt
   ```
3. Run Streamlit in the background and expose port `8501`:
   ```python
   import subprocess, urllib.request
   print("Tunnel Password (Public IP):", urllib.request.urlopen("https://ipv4.icanhazip.com").read().decode().strip())
   subprocess.Popen(["streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"])
   !npx --yes localtunnel --port 8501
   ```
4. Click the generated `loca.lt` URL and paste the printed IP address as the tunnel password.
