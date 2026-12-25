if __name__ == "__main__":
    with open("../../CHANGELOG.md") as f:
        temp = f.readlines()

    commit, name, date, msg = [], [], [], []

    for line in temp:
        line = line.split('\t')
        commit.append(line[0])
        name.append(line[1])
        date.append(line[2])
        msg.append(line[3])

    date_year_month = [x[:7] for x in date]
    unique = sorted(list(set(date_year_month)), reverse=True)

    final_lines = []

    for year_month in unique:
        final_lines.append(f"# {year_month}\n\n")

        for idx in range(len(date)):
            if date[idx][:7] == year_month:
                l = f"- {commit[idx]} {name[idx]} {date[idx]} {msg[idx]}"
                final_lines.append(l)
        final_lines.append("\n")

    with open('../../CHANGELOG.md', 'w') as f:
        for l in final_lines:
            f.write(l)
