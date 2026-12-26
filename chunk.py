import re 
text =""" 
مادة 1: الموظف له أجازة سنوية 21 يوم .
مادة 2: فترة الإختبار لا تزيد عن 3 شهور.
مادة 3: مواعيد العمل 8ساعات ف اليوم.
"""
chunks = re.split(r"\n(?=مادة)",text.strip())
for i ,chunk in enumerate(chunks):
    print(i, "->", chunk)
    