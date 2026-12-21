import Experiment as start 

if __name__ == "__main__":
    #t = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    #for value in t: 
    #    analysis = start.StabilityAnalysis(value)
    #    analysis.plot()

    analysis = start.StabilityAnalysis(0)
    animation = analysis.animate()
    animation.create_animation(duration_ms=1200)
