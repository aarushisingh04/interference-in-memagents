import re

# Read the file
with open('experiments/generate_plots.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Dictionary of replacements for architecture labels
arch_replacements = [
    # Pattern: arch.replace('_', ' ').title() -> format_arch_label(arch)
    (r"arch\.replace\('_', ' '\)\.title\(\)", "format_arch_label(arch)"),
    # Pattern: a.replace('_', '\n').title() -> format_arch_label(a).replace(' ', '\n')
    (r"a\.replace\('_', '\\\\n'\)\.title\(\)", r"format_arch_label(a).replace(' ', '\\n')"),
    # Pattern: a.replace('_', ' ').title() -> format_arch_label(a)
    (r"a\.replace\('_', ' '\)\.title\(\)", "format_arch_label(a)"),
]

# Pattern for scenarios
scenario_replacements = [
    (r"s\.replace\('_', ' '\)\.title\(\)", "format_scenario_label(s)"),
    (r"scenario\.replace\('_', ' '\)\.title\(\)", "format_scenario_label(scenario)"),
]

# Apply replacements
for pattern, replacement in arch_replacements + scenario_replacements:
    content = re.sub(pattern, replacement, content)

# Comment out ax.set_title lines (titles should be in LaTeX captions)
lines = content.split('\n')
new_lines = []
for line in lines:
    if 'ax.set_title(' in line and not line.strip().startswith('#'):
        # Comment out the line
        indent = len(line) - len(line.lstrip())
        new_lines.append(' ' * indent + '# ' + line.lstrip())
    else:
        new_lines.append(line)

content = '\n'.join(new_lines)

# Write back
with open('experiments/generate_plots.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Fixed all label formatting and removed chart titles')
print('Lines modified for set_title:', [i+1 for i, l in enumerate(lines) if 'ax.set_title(' in l and not l.strip().startswith('#')])
