from pathlib import Path

root = Path("Network_dataset_Bro")

attacks = set()

# BENIGN class
attacks.add("BENIGN")

# read attack folders
attack_root = root / "normal_attack_Bro"

for folder in attack_root.iterdir():
    if folder.is_dir():
        name = folder.name.replace("normal_", "")
        attacks.add(name)

# pandas cat.codes sorts alphabetically
sorted_attacks = sorted(attacks)

mapping = {i: attack for i, attack in enumerate(sorted_attacks)}

print("\nAttack Type Mapping:\n")

for k, v in mapping.items():
    print(f"{k} -> {v}")