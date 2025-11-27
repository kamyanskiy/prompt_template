import yaml

with open("prompts.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

def get_prompt(data, prompt_name, version=None):
    current = data["support_answer"]["current"]
    if not version:
        version = current
    return data["support_answer"]["versions"].get(version)


# # Если version не указан, вернёт v2 (текущая версия)
print(get_prompt(data, "support_answer"))  # вернёт текст v2
#
# # Если version указан явно
print(get_prompt(data, "support_answer", "v1"))  # вернёт текст v1
print(get_prompt(data, "support_answer", "v2"))  # вернёт текст v2