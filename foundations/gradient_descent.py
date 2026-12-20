class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        # Round final answer to 5 decimal places
        step = 0
        x = init
      
        for step in range (iterations):
            if iterations == 0:
                return x
            x = x - learning_rate*(2*x)
            print("step", step,"f'(x): ",round(x,5),"learning_rate:",learning_rate, "init:",init)
        
        return round(x,5)
        pass
