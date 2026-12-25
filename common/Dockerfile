FROM ubuntu:26.04

WORKDIR /app

COPY . /app

RUN apt-get update && apt-get install -y cron
RUN chmod +x /app/scripts/cronscript.sh

# Create the log file to be able to run tail
RUN touch /var/log/cron.log

RUN (crontab -l ; echo "*/5 * * * * /app/scripts/cronscript.sh" >> /var/log/cron.log) | crontab

CMD cron && tail -f /var/log/cron.log
