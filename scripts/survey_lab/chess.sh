set -eu
mkdir -p .lab/survey_lab
cd .lab/survey_lab
if ! unzip -tq chess.zip >/dev/null; then
    curl -fsSL --retry 2 -C - https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/chess.zip -o chess.zip
fi
unzip -nq chess.zip chess/seq-01.zip chess/seq-03.zip chess/seq-05.zip 'chess/*Split.txt'
cd chess
unzip -nq seq-01.zip "seq-01/frame-*"
unzip -nq seq-03.zip "seq-03/frame-*"
unzip -nq seq-05.zip "seq-05/frame-*"
