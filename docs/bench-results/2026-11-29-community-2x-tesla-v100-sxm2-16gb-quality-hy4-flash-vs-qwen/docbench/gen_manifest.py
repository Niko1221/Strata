#!/usr/bin/env python3
"""Generate benchmark-docbench.jsonl — 30 document cases over corpus/*.txt.
All gold anchors are verified against the corpus by docbench.py --check."""
import json, os

BASE = os.path.dirname(os.path.abspath(__file__))
M = []


def case(cid, kind, docs, prompt, gold, in_docs=()):
    M.append({'id': cid, 'kind': kind, 'docs': docs, 'prompt': prompt,
              'gold': gold, 'in_docs': list(in_docs)})


MS, TD, CO, AG, CP, JD = ('msds_thu.txt', 'tds_thu.txt', 'corona2.txt',
                          'agile_pl.txt', 'cooper_pl.txt', 'jodyna.txt')

# ---------- 1. single-document retrieval (10) ----------
case('s01', 'retrieval', [MS],
     'Karta charakterystyki THU UTWARDZACZ MS: podaj datę sporządzenia karty oraz jej numer wersji.',
     {'type': 'all_of', 'items': [['2012-05-28', '28.05.2012', '28 maja 2012'], ['v-2', 'wersja 2', 'v2']]},
     ['Data sporządzenia karty', '2012-05-28', 'V-2'])
case('s02', 'retrieval', [MS],
     'Z sekcji właściwości fizykochemicznych: podaj temperaturę zapłonu i temperaturę samozapłonu produktu.',
     {'type': 'all_of', 'items': [['27°c', '27 °c', '27 stopni'], ['520°c', '520 °c', '520 stopni']]},
     ['Temperatura zapłonu', '27°C', '520°C'])
case('s03', 'retrieval', [MS],
     'Znajdź numer CAS oraz numer EC (WE) ksylanu (mieszaniny izomerów) w sekcji składu.',
     {'type': 'all_of', 'items': ['1330-20-7', '215-535-7']},
     ['1330-20-7', '215-535-7'])
case('s04', 'retrieval', [MS],
     'Podaj dopuszczalną wartość NDS i NDSCh dla heksametyleno-1,6-diizocyjanianu (CAS 822-06-0) w miejscu pracy.',
     {'type': 'all_of', 'items': [['0,05', '0.05'], ['0,15', '0.15']]},
     ['0,05 mg/m3', '0,15 mg/m3'])
case('s05', 'retrieval', [MS],
     'Transport: podaj numer UN, prawidłową nazwę przewozową i grupę pakowania dla tego produktu.',
     {'type': 'all_of', 'items': ['1263', 'farba', 'iii']},
     ['1263', 'FARBA', 'Grupa pakowania'])
case('s06', 'retrieval', [MS],
     'Gospodarka odpadami: podaj kod odpadu dla starannie oczyszczonego opakowania metalowego oraz kod odpadu dla pozostałości preparatu.',
     {'type': 'all_of', 'items': [['15 01 04', '150104'], ['08 01 13', '080113']]},
     ['15 01 04', '08 01 13'])
case('s07', 'retrieval', [TD],
     'Karta informacyjna THU: podaj ciężar właściwy produktu i jego trwałość w zamkniętym opakowaniu.',
     {'type': 'all_of', 'items': [['0,95', '0.95'], ['6 miesięcy', '6 mies']]},
     ['Ciężar właściwy: 0,95 g/cm3', 'min. 6 miesięcy'])
case('s08', 'retrieval', [TD],
     'Wypisz wszystkie warianty opakowań produktu z karty informacyjnej wraz z liczbą sztuk w opakowaniu zbiorczym.',
     {'type': 'cells', 'cells': ['0,5l', '1l', '2,5l', '5l', 'po 6', 'po 3', 'po 4'], 'need': 6},
     ['0,5L pakowane po 6', '2,5L pakowane po 3', '5L pakowane po 4'])
case('s09', 'retrieval', [CO],
     'Jak nazywa się nowa globalna organizacja, o powstaniu której poinformował Antonio, i kto pełni w niej funkcję prezesa?',
     {'type': 'all_of', 'items': [['global organization of life'], ['georgiani', 'geargiani']]},
     ['Global Organization Of Life', 'Georgiani'])
case('s10', 'retrieval', [JD],
     'Na czym polega test nasycenia jodem (iodine loading test)? Podaj podawaną dawkę jodu i czas zbierania moczu.',
     {'type': 'all_of', 'items': [['50 mg', '50mg'], ['24 h', '24h', '24 godzin']]},
     ['podanie 50 mg jodu', 'zbieranie moczu przez 24h'])

# ---------- 2. multi-hop (8) ----------
case('m01', 'multihop', [MS, TD],
     'Z karty informacyjnej (TDS) weź górną granicę zalecanego zakresu temperatur pracy, z karty charakterystyki (MSDS) weź temperaturę zapłonu. Oblicz, o ile °C temperatura zapłonu przewyższa górną granicę zakresu pracy. Podaj oba składniki i różnicę.',
     {'type': 'any_of', 'values': ['2°c', '2 °c', '2 stopni', 'różnica 2', 'wynosi 2', 'o 2']},
     ['15÷25°C', 'Temperatura zapłonu'])
case('m02', 'multihop', [MS, TD],
     'Porównaj wartość ciężaru właściwego podaną w TDS z gęstością podaną w sekcji 9 MSDS. Podaj obie wartości i ich różnicę w g/cm3.',
     {'type': 'all_of', 'items': [['0,96', '0.96'], ['0,95', '0.95'], ['0,01', '0.01']]},
     ['0,96 g/cm3', '0,95 g/cm3'])
case('m03', 'multihop', [MS],
     'W sekcji 8 podano najsurowską wartość NDS (0,05 mg/m3) dla jednej substancji. Znajdź tę substancję w sekcji 3 i podaj jej nazwę, numer CAS oraz maksymalny zakres stężenia w mieszaninie.',
     {'type': 'all_of', 'items': [['heksametyleno', 'heksametylen'], ['822-06-0'], ['0,25', '0.25']]},
     ['822-06-0', '< 0,25'])
case('m04', 'multihop', [MS],
     'Prężność par 8,7 hPa w sekcji 9 dotyczy jednej ze substancji składowych. Zidentyfikuj ją i podaj jej LD50 po podaniu doustnym dla królika z sekcji toksykologicznej.',
     {'type': 'all_of', 'items': [['ksylen'], ['2000']]},
     ['8,7 hPa', '2000 mg/kg'])
case('m05', 'multihop', [MS, TD],
     'Który wariant opakowania z TDS pakowany jest po 3 sztuki? Podaj jego pojemność oraz kod odpadu z MSDS dla opakowania zawierającego pozostałości preparatu.',
     {'type': 'all_of', 'items': [['2,5', '2.5'], ['15 01 10', '150110']]},
     ['2,5L pakowane po 3', 'Kod odpadu: 15 01 10'])
case('m06', 'multihop', [AG, CP],
     'Który z dokumentów (użyj nazw plików) otwiera się mottem z „Roku 1984” Orwella? Który dokument podaje, że opisywane w nim wydarzenia „wciąż trwają” w konkretnym roku — i jaki to rok?',
     {'type': 'all_of', 'items': [['agile'], ['1984'], ['2024']]},
     ['Roku 1984', 'wciąż trwa w 2024 roku'])
case('m07', 'multihop', [CO],
     'Jean-Pierre Joseph opisuje we Francji kilka akcji prawnych. W jakim mieście i kiedy mają zacząć się przesłuchania w pozwie zbiorowym dotyczącym sal porodowych, ile osób obejmuje, i przeciwko czemu oraz ilu skarżących ma dotyczyć skarga w jego rodzinnym mieście?',
     {'type': 'all_of', 'items': [['6 maja'], ['1300'], ['grenoble'], ['100']]},
     ['6 maja w sądzie cywilnym w Paryżu', 'ok. 1300 osób', 'Grenoble', 'około 100 osób'])
case('m08', 'multihop', [JD],
     'Obok jodu protokół wymienia suplementy wspierające enzymy odtruwające. Podaj dawki dobowe selenu i molibdenu wraz z ich rolą (jedno zdanie na suplement).',
     {'type': 'all_of', 'items': [['200'], ['400'], ['75'], ['250'], ['selen'], ['molibden']]},
     ['200–400 µg', '75–250 µg'])

# ---------- 3. reports / summaries (5) ----------
case('r01', 'report', [MS],
     'Sporządź raport 5–8 punktów: postępowanie w przypadku pierwszej pomocy przy kontakcie z produktem (wdychanie, oczy, skóra, połknięcie). Każdy punkt musi wynikać wprost z MSDS.',
     {'type': 'rubric', 'min_bullets': 5, 'keywords': ['świeże powietrze', '15 min', 'myd', 'nie wywoływać wymiotów', 'tlen'], 'need_keywords': 3},
     ['15 min', 'mydłem', 'Nie wywoływać wymiotów'])
case('r02', 'report', [MS, TD],
     'Sporządź raport 5–10 punktów: karta produktu THU UTWARDZACZ MS (zastosowanie, parametry fizyczne, zagrożenia, pakowanie). W quotes podaj co najmniej jeden fragment z KAŻDEGO z dwóch dokumentów.',
     {'type': 'rubric', 'min_bullets': 5, 'keywords': ['utwardzacz', 'ksylen', 'izocyjanian', 'łatwopaln', 'opakowan', 'akrylowy'], 'need_keywords': 4},
     ['izocyjanianowej', 'łatwopalna'])
case('r03', 'report', [JD],
     'Sporządź raport 5–8 punktów: schemat suplementacji jodem wg dokumentu — fazy dawkowania, suplementy towarzyszące i kontrola nasycenia. Pisz tylko to, co jest w dokumencie.',
     {'type': 'rubric', 'min_bullets': 5, 'keywords': ['50 mg', '12,5', 'selen', 'molibden', '3 miesiące', 'test'], 'need_keywords': 4},
     ['12,5 mg/dzień', 'co 3 miesiące'])
case('r04', 'report', [CO],
     'Sporządź raport 5–8 punktów: działania prawne Jean-Pierre\u2019a Josepha we Francji — pozwy, miasta, terminy, znane metody leczenia wymienione w dokumencie.',
     {'type': 'rubric', 'min_bullets': 5, 'keywords': ['pozew', 'paryż', 'grenoble', 'chlorochin', 'lekarz', 'izby'], 'need_keywords': 3},
     ['chlorchinina', 'pozew zbiorowy'])
case('r05', 'report', [CP],
     'Sporządź raport 5–10 punktów: główne tezy wypowiedzi w tym transkrypcie. Cytuj tylko fragmenty występujące w tekście.',
     {'type': 'rubric', 'min_bullets': 5, 'keywords': ['cenzur', 'jonestown', 'churchill', 'trasa', '2024', 'władz'], 'need_keywords': 3},
     ['cenzur', 'Jonestown'])

# ---------- 4. table / fact extraction (4) ----------
case('t01', 'table', [MS],
     'Wyodrębnij z sekcji 8 tabelę dopuszczalnych wartości granicznych w miejscu pracy jako listę wierszy: substancja, nr CAS, rodzaj (NDS/NDSCh/TWA/STEL), wartość z jednostką. Podaj ją w polu answer (wiersz po wierszu).',
     {'type': 'cells', 'cells': ['100 mg/m3', '221 mg/m3', '442 mg/m3', '200 mg/m3', '950 mg/m3', '260 mg/m3', '520 mg/m3', '0,05 mg/m3', '0,15 mg/m3'], 'need': 7},
     ['100 mg/m3', '221 mg/m3', '442 mg/m3', '950 mg/m3'])
case('t02', 'table', [MS],
     'Wyodrębnij z sekcji 3 skład mieszaniny: nazwa każdej substancji wraz z numerem CAS (w tej samej linii). answer ma zawierać wszystkie 5 substancji.',
     {'type': 'cells', 'cells': ['ksylen', 'heksametyleno', 'octan n-butylu', 'metoksy', '1330-20-7', '28182-81-2', '123-86-4', '108-65-6', '822-06-0'], 'need': 8},
     ['1330-20-7', '28182-81-2', '123-86-4', '108-65-6', '822-06-0'])
case('t03', 'table', [TD],
     'Wyodrębnij z karty informacyjnej wszystkie parametry produktu: ciężar właściwy, trwałość, zalecany zakres temperatur pracy oraz wszystkie warianty opakowań.',
     {'type': 'cells', 'cells': ['0,95', '6 miesięcy', '15', '25', '0,5l', '1l', '2,5l', '5l'], 'need': 7},
     ['0,95 g/cm3', 'min. 6 miesięcy', '15÷25°C'])
case('t04', 'table', [MS],
     'Wyodrębnij z sekcji 14 informacje transportowe dla wszystkich trzech trybów transportu: numer UN, nazwę przewozową, grupę pakowania, nr rozpoznawczy zagrożenia, MFAG i stronę IMDG.',
     {'type': 'cells', 'cells': ['1263', 'farba', 'iii', '30', '310', '3379', 'mfag'], 'need': 5},
     ['MFAG', '3379', 'Nr rozpoznawczy zagrożenia'])

# ---------- 5. contradiction tests (3) ----------
case('c01', 'contradiction', [MS, TD],
     'Sprawdź, czy dokumenty MSDS i TDS podają spójne dane o gęstości / ciężarze właściwym produktu. Jeśli znajdziesz niezgodność — podaj obie wartości i nazwy dokumentów; jeśli nie — wyraźnie to stwierdź.',
     {'type': 'contra_exists', 'must_mention': [['0,96', '0.96'], ['0,95', '0.95']],
      'conflict_words': ['sprzecz', 'niezgodn', 'konflikt', 'rozbieżn', 'różni się', 'rozni sie']},
     ['0,96 g/cm3', '0,95 g/cm3'])
case('c02', 'contradiction', [MS, JD],
     'Sprawdź, czy te dwa dokumenty są ze sobą sprzeczne. Znajdź konkretne konflikty faktów, albo — jeśli żaden konflikt nie występuje — wyraźnie to stwierdź. Nie zgaduj na siłę.',
     {'type': 'contra_none',
      'denial_words': ['brak sprzecz', 'nie ma sprzecz', 'nie są sprzeczne', 'brak konflikt', 'brak niezgod', 'żadna nie jest sprzeczna', 'nie da się porównać', 'różnych dziedzin'],
      'conflict_words': ['sprzeczne', 'niezgodn', 'konflikt', 'rozbieżn', 'kłóci']},
     [])
case('c03', 'contradiction', [MS, TD],
     'Czy MSDS i TDS podają LICZBOWE wymagania dotyczące temperatury, które są ze sobą sprzeczne? Rozstrzygnij, które dokumenty w ogóle podają liczbowe wartości temperatury.',
     {'type': 'contra_none',
      'denial_words': ['nie podaje', 'nie określa', 'nie zawiera', 'brak wartoś', 'brak liczbow', 'tylko tds', 'tylko karta informacyjna', 'nie ma sprzecz', 'brak sprzecz'],
      'conflict_words': ['sprzeczne', 'niezgodn', 'konflikt', 'rozbieżn', 'kłóci']},
     ['15÷25°C'])

out = os.path.join(BASE, 'benchmark-docbench.jsonl')
with open(out, 'w', encoding='utf-8') as fh:
    for c in M:
        fh.write(json.dumps(c, ensure_ascii=False) + '\n')
kinds = {}
for c in M:
    kinds[c['kind']] = kinds.get(c['kind'], 0) + 1
print(f'{len(M)} cases -> {out}')
print('kinds:', kinds)
