import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt


temp = ctrl.Antecedent(np.arange(0, 101, 1), 'temperature') # Температура води (0-100 C)
pressure = ctrl.Antecedent(np.arange(0, 11, 1), 'pressure') # Напір (0-10 атм)


hot_valve = ctrl.Consequent(np.arange(-90, 91, 1), 'hot_valve')
cold_valve = ctrl.Consequent(np.arange(-90, 91, 1), 'cold_valve')



temp['cold'] = fuzz.trimf(temp.universe, [0, 0, 25])
temp['cool'] = fuzz.trimf(temp.universe, [15, 35, 55])
temp['warm'] = fuzz.trimf(temp.universe, [45, 60, 75])
temp['not_very_hot'] = fuzz.trimf(temp.universe, [65, 80, 90])
temp['hot'] = fuzz.trimf(temp.universe, [85, 100, 100])

pressure['weak'] = fuzz.trimf(pressure.universe, [0, 0, 4])
pressure['not_very_strong'] = fuzz.trimf(pressure.universe, [2, 5, 8])
pressure['strong'] = fuzz.trimf(pressure.universe, [6, 10, 10])


angle_names = ['big_left', 'med_left', 'small_left', 'zero', 'small_right', 'med_right', 'big_right']

hot_valve.automf(names=angle_names)
cold_valve.automf(names=angle_names)


#Вода гаряча і напір сильний -> Гарячий: сер. вліво, Холодний: сер. вправо
rule1 = ctrl.Rule(temp['hot'] & pressure['strong'], (hot_valve['med_left'], cold_valve['med_right']))

#Вода гаряча і напір не дуже сильний -> Холодний: сер. вправо
rule2 = ctrl.Rule(temp['hot'] & pressure['not_very_strong'], cold_valve['med_right'])

#Вода не дуже гаряча і напір сильний -> Гарячий: нев. вліво
rule3 = ctrl.Rule(temp['not_very_hot'] & pressure['strong'], hot_valve['small_left'])

#Вода не дуже гаряча і напір слабкий -> Обидва: нев. вправо
rule4 = ctrl.Rule(temp['not_very_hot'] & pressure['weak'], (hot_valve['small_right'], cold_valve['small_right']))

#Вода тепла і напір не дуже сильний -> Залишити (zero) - за замовчуванням нічого не змінюємо або ставимо zero
rule5 = ctrl.Rule(temp['warm'] & pressure['not_very_strong'], (hot_valve['zero'], cold_valve['zero']))

#Вода прохолодна і напір сильний -> Гарячий: сер. вправо, Холодний: сер. вліво
rule6 = ctrl.Rule(temp['cool'] & pressure['strong'], (hot_valve['med_right'], cold_valve['med_left']))

#Вода прохолодна і напір не дуже сильний -> Гарячий: сер. вправо, Холодний: нев. вліво
rule7 = ctrl.Rule(temp['cool'] & pressure['not_very_strong'], (hot_valve['med_right'], cold_valve['small_left']))

#Вода холодна і напір слабкий -> Гарячий: вел. вправо
rule8 = ctrl.Rule(temp['cold'] & pressure['weak'], hot_valve['big_right'])

#Вода холодна і напір сильний -> Гарячий: сер. вліво, Холодний: сер. вправо
rule9 = ctrl.Rule(temp['cold'] & pressure['strong'], (hot_valve['med_left'], cold_valve['med_right']))

#Вода тепла і напір сильний -> Обидва: нев. вліво
rule10 = ctrl.Rule(temp['warm'] & pressure['strong'], (hot_valve['small_left'], cold_valve['small_left']))

#Вода тепла і напір слабкий -> Обидва: нев. вправо
rule11 = ctrl.Rule(temp['warm'] & pressure['weak'], (hot_valve['small_right'], cold_valve['small_right']))

water_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9, rule10, rule11])
water_simulation = ctrl.ControlSystemSimulation(water_ctrl)


water_simulation.input['temperature'] = 90
water_simulation.input['pressure'] = 8
water_simulation.compute()

print("--- Результат Завдання 1 ---")
print(f"Кут гарячого крану: {water_simulation.output.get('hot_valve', 0):.2f}")
print(f"Кут холодного крану: {water_simulation.output.get('cold_valve', 0):.2f}")

t_range = np.arange(0, 100, 5)
p_range = np.arange(0, 10, 1)
x, y = np.meshgrid(t_range, p_range)
z = np.zeros_like(x)

for i in range(p_range.size):
    for j in range(t_range.size):
        water_simulation.input['temperature'] = x[i, j]
        water_simulation.input['pressure'] = y[i, j]
        try:
            water_simulation.compute()
            z[i, j] = water_simulation.output.get('hot_valve', 0)
        except:
            z[i, j] = 0

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(x, y, z, cmap='viridis')
ax.set_xlabel('Температура')
ax.set_ylabel('Напір')
ax.set_zlabel('Кут гарячого крану')
plt.title('Поверхня керування гарячим краном (Task 1)')
plt.savefig('Task1_Surface.png')
plt.show()

temp.view()
plt.title('Вхід: Температура')
plt.show()

temp.view()
plt.title('Функції належності для Температури')
plt.show()

pressure.view()
plt.title('Функції належності для Напору')
plt.show()

hot_valve.view()
plt.title('Функції належності для Гарячого крану')
plt.show()

cold_valve.view()
plt.title('Функції належності для Холодного крану')
plt.show()