from encoder import encode_text

text = open("tekst.txt", encoding="utf-8").read()
b = encode_text(text, width=32)

print(b.unicode())
if b.skipped:
    print("Pominięte znaki:", b.skipped)

with open("wynik.pef", "w", encoding="utf-8") as f:
    f.write(b.pef(rows=25, title="Mój tekst"))