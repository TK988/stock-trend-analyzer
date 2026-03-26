"""main.py — entry point for the Stock Trend Analyzer GUI."""

from stock_analyzer.gui import App


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
