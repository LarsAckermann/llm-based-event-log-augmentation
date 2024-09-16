import logging

logging.basicConfig(level=logging.ERROR, filename='error.log', encoding='utf-8')

try:
    assert 1 == 2, 'What the hell?'
except AssertionError as Argument:
    logging.exception('Nö')
