import base64, os

data = open('logo.png', 'rb').read()
b64 = base64.b64encode(data).decode()

with open('logo_data.py', 'w') as f:
    f.write(f'LOGO_BASE64 = "{b64}"\n')

print(f'Written logo_data.py ({len(b64)} chars)')
