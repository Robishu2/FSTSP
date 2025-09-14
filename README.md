# Flying Sidekick TSP - Genetic Algorithm Solution

This project was my **Bachelor Thesis**, investigating how a **genetic algorithm** can solve the **Flying Sidekick Traveling Salesman Problem (FSTSP)**.  

The FSTSP is a variant of the Traveling Salesman Problem where a **truck and a drone** must visit each node in the shortest possible time.  

## Approach

My solution uses a **genetic algorithm** to find a good heuristic solution:

1. **Initialization**: Start with either:
   - The optimal solution for the truck-only TSP, or  
   - A route generated using the 2-opt heuristic.  

2. **Route modification**: Randomly add drones along the truck route, allowing the algorithm to explore different ways to dispatch the drone.  

3. **Generations**: Repeat the modification and selection process over multiple generations to find routes that minimize total delivery time.  

The algorithm outputs a **high-quality route** for both the truck and drone combination.

## Files

- `Genetic_Algorithm.py` — implementation of the genetic algorithm  
- `TSPLIB Datasets/` — benchmark datasets used in the project  

## Dependencies

- Python 3.10+  
- NumPy  
- Matplotlib  
- Pandas  
- py2opt

## Test Data

The project uses benchmark instances from **[TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/)**, which contains standard TSP datasets.  

All datasets used in this project are included in the `TSPLIB Datasets/` folder:

- `berlin52.tsp` / `berlin52.opt.tour`  
- `eil51.tsp` / `eil51.opt.tour`  
- `eil76.tsp` / `eil76.opt.tour`  
- `oliver30.tsp` / `oliver30.opt.tour`  
- `st70.tsp` / `st70.opt.tour`  

These files provide the nodes and optimal tours for testing the genetic algorithm.
