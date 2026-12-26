import sys

from fpvedit.app import main
from fpvedit.app.ownexe import COMBINED_ARG

combined = COMBINED_ARG in sys.argv[1:]
if combined:
    sys.argv.remove(COMBINED_ARG)
sys.exit(main(combined=combined))
