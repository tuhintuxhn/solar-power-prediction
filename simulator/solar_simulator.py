
import numpy as np
import matplotlib.pyplot as plt


def calculate_solar_energy(sunlight_hours, panel_area, efficiency, temperature):
    base_temperature = 25
    temperature_factor = 1 - 0.005 * (temperature - base_temperature)
    energy = sunlight_hours * panel_area * efficiency * temperature_factor
    return energy


def simulate_energy_production():
    panel_area = float(input("Enter the solar panel area (in m²): "))
    efficiency = float(input("Enter the solar panel efficiency (in decimal, e.g., 0.15 for 15%): "))
    temperature = float(input("Enter the average temperature (in °C): "))

    days = np.arange(1, 8)
    sunlight_hours = np.random.uniform(4, 8, size=7)

    energy_production = [
        calculate_solar_energy(h, panel_area, efficiency, temperature)
        for h in sunlight_hours
    ]

    plt.figure(figsize=(10, 5))
    plt.plot(days, energy_production, marker='o', linestyle='-', color='b')
    plt.title("Solar Energy Production Over a Week")
    plt.xlabel("Day")
    plt.ylabel("Energy Production (kWh)")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    simulate_energy_production()
