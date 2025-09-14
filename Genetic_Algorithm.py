"""
Name: Robin Bildirici
Supervisor: Erik van der Sluis
Faculty: Economics & Business Economics
Thesis: Last mile delivery using flying sidekicks

The goal of this python script is to implement the genetic algorithm described in the paper
to try to solve the flying sidekick traveling salesman problem
"""

import matplotlib.pyplot as plt
import numpy as np
from py2opt.routefinder import RouteFinder
import random

"""
Reads the coordinates from a file and puts the data in an array

Input:
- filename: Path to the file

Output:
- coordinates: List representing the coordinates
"""
def read_tsp_file(filename):
    coordinates = []
    with open(filename, 'r') as file:
        lines = file.readlines()
        read_coordinates = False
        for line in lines:
            if line.startswith("NODE_COORD_SECTION"):
                read_coordinates = True
                continue
            elif line.startswith("EOF"):
                read_coordinates = False
            if read_coordinates:
                parts = line.strip().split()
                if len(parts) == 3:
                    x = float(parts[1])
                    y = float(parts[2])
                    coordinates.append((x, y))
    return coordinates

"""
Reads the optimal route from a file and puts the data in an array

Input:
- file_path: Path to the file

Output:
- optimal_route: Array with the optimal route
"""
def read_optimal_route(file_path):
    optimal_route = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        tour_section_index = lines.index("TOUR_SECTION\n") + 1
        while lines[tour_section_index] != "-1\n":
            optimal_route.append(int(lines[tour_section_index]))
            tour_section_index += 1
    return optimal_route

"""
Calculates the euclidean distance between two coordinates

Input:
- coord1: The first coordinate
- coord2: The second coordinate

Output:
- distance: The Euclidian distance between the coordinates
"""
def euclidean_distance(coord1, coord2):
    distance = np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord2[1] - coord1[1]) ** 2)
    return distance

"""
Calculates the distance matrix of the coordinates

Input:
- coordinates: List representing the coordinates

Output:
- distance_matrix: 2D numpy array representing the distance matrix
"""
def calculate_distance_matrix(coordinates):
    dimension = len(coordinates)
    distance_matrix = np.zeros((dimension, dimension))

    for i in range(dimension):
        for j in range(dimension):
            if i != j:
                distance_matrix[i][j] = euclidean_distance(coordinates[i], coordinates[j])

    return distance_matrix

"""
Plots the Truck route and the drone route in a graph

Input:
- coordinates: List representing the coordinates
- best_route: List representing the best truck route
- drone_route: List representing the drone route
"""
def plot_best_route(coordinates, best_route, drone_route=None):
    plt.figure(figsize=(8, 6))

    # Plots the nodes
    for i, (x, y) in enumerate(coordinates):
        if i == 0:
            plt.scatter(x, y, color='orange', label='Depot')
        else:
            plt.scatter(x, y, color='blue')
        # plt.text(x, y, str(i + 1), fontsize=9, ha='right')

    # Plots the truck route
    for i in range(len(best_route)):
        start_index = best_route[i] - 1
        end_index = best_route[(i + 1) % len(best_route)] - 1
        start_city = coordinates[start_index]
        end_city = coordinates[end_index]
        plt.plot([start_city[0], end_city[0]], [start_city[1], end_city[1]], color='red', label='Truck Route' if i == 0 else "")

    # Plots the drone route
    if drone_route:
        for i in range(len(drone_route) - 1):
            start_index = drone_route[i] - 1
            end_index = drone_route[i + 1] - 1
            if (drone_route[i] not in best_route) or (drone_route[i + 1] not in best_route):
                start_city = coordinates[start_index]
                end_city = coordinates[end_index]
                plt.plot([start_city[0], end_city[0]], [start_city[1], end_city[1]], color='green', linestyle='dashed', label='Drone Route' if i == 0 else "")

    plt.title('Best TSP Route with Drone')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.legend()
    plt.tight_layout()
    plt.show()

"""
Removes duplicates from a list while remaing the order

Input:
- seq: List that gets checked for duplicates

Output:
- List without duplicates
"""
def remove_duplicates(seq):
    seen = set()
    seen_add = seen.add
    return [x for x in seq if not (x in seen or seen_add(x))]

"""
Adds drone delivery to the truck only route, this is an implementation of Algorithm 2 in the paper

Input:
- truck_route: List representing the truck route
- coordinates: List representing the coordinates

Output:
- new_truck_route: Modified truck route
- drone_route: Generated drone route
- total_time: Total time taken for the modified route
"""
def add_drones(truck_route, coordinates):
    dist = calculate_distance_matrix(coordinates)
    new_truck_route = [truck_route[0]]
    drone_route = []
    visited_by_drone = set()

    i = 0
    while i < len(truck_route) - 2:
        drone_start = truck_route[i]
        drone_target = truck_route[i + 1]
        truck_next = truck_route[i + 2]

        if (random.choices([True, False], weights=[0.5, 1 - 0.5])[0] and
            drone_target not in visited_by_drone):

            drone_route.append(drone_start)
            drone_route.append(drone_target)
            drone_route.append(truck_next)

            visited_by_drone.add(drone_target)
            i += 1
        new_truck_route.append(truck_route[i + 1])
        i += 1

    if i == len(truck_route) - 2:
        new_truck_route.append(truck_route[-1])

    drone_route = remove_duplicates(drone_route)

    total_time = fix_calculate_time(new_truck_route, drone_route, dist)

    return new_truck_route, drone_route, total_time

"""
Creates the initial population for the genetic algorithm

Input:
- truck_routes: List of initial truck routes
- coordinates: List representing the coordinates
- population_size_per_route: Size of the population per route

Output:
- start_population: List of individuals representing the initial population
"""
def create_initial_population(truck_routes, coordinates, population_size_per_route):
    start_population = []
    unique_routes = set()

    if isinstance(truck_routes[0], int):
        truck_routes = [truck_routes]

    if len(truck_routes) == 1:
        population_size_per_route *= 10

    for truck_route in truck_routes:
        for _ in range(population_size_per_route):
            new_truck_route, drone_route, total_time = add_drones(truck_route, coordinates)
            truck_route_tuple = tuple(new_truck_route)

            retries = 0
            while truck_route_tuple in unique_routes:
                new_truck_route, drone_route, total_time = add_drones(truck_route, coordinates)
                truck_route_tuple = tuple(new_truck_route)
                retries += 1

            if truck_route_tuple not in unique_routes:
                unique_routes.add(truck_route_tuple)
                individual = {
                    "id": len(start_population),
                    "truck_only_route": truck_route,
                    "truck_route": new_truck_route,
                    "drone_route": drone_route,
                    "total_time": total_time
                }
                start_population.append(individual)

    return start_population

"""
Selects the top parents from the population based on their total time

Input:
- population: List of individuals representing the population

Output:
- sorted_population: List of the top parents
"""
def parent_selection(population):
    sorted_population = sorted(population, key=lambda x: x['total_time'])
    return sorted_population[:10]

"""
Calculates the total time for a given truck and drone route

Input:
- truck_route: List representing the truck route
- drone_route: List representing the drone route
- d: Distance matrix

Output:
- total_time: Total time for the given routes
"""
def fix_calculate_time(truck_route, drone_route, d):
    # Adds a large penalty when the drone visit more than one node without going to the truck first
    for i in range(len(drone_route)):
        if drone_route[i] not in truck_route and drone_route[(i+1)%len(drone_route)] not in truck_route:
            return 10000000

    total_time = 0
    i = 0
    while i < len(truck_route) - 1:
        if truck_route[i] in drone_route:
            drone_index = drone_route.index(truck_route[i%len(truck_route)])
            if drone_route[(drone_index+1)%len(drone_route)] in truck_route or drone_index == len(drone_route) - 1:
                total_time += d[truck_route[i] - 1, truck_route[(i+1)%len(truck_route)] - 1]
            else:
                truck_leg = d[truck_route[i] - 1, truck_route[i+1] - 1]
                drone_leg = 0.5*(d[drone_route[drone_index] - 1, drone_route[(drone_index+1)%len(drone_route)] - 1] + d[drone_route[(drone_index+1)%len(drone_route)] - 1, drone_route[(drone_index+2)%len(drone_route)] - 1])
                total_time += max(truck_leg, drone_leg)
        else:
            total_time += d[truck_route[i] - 1, truck_route[(i+1)%len(truck_route)] - 1]

        i += 1

    total_time += d[truck_route[-1] - 1, truck_route[0] - 1]

    return total_time

"""
Evolves a population of routes to minimize total time using a genetic algorithm like its described in Algorithm 1 in the paper

Input:
- initial_population: List of individuals representing the initial population
- iterations: Number of generations to run the algorithm
- generation_size: Size of each new generation
- distance_matrix: 2D numpy array representing the distance matrix
- more_nodes: Boolean indicating which version of the crossover should be used, more explanation in the main function

Output:
- population: Final evolved population
"""
def genetic_algorithm(initial_population, iterations, generation_size, distance_matrix, more_nodes):
    population = initial_population
    unique_routes = set(tuple(ind['truck_route']) for ind in population)

    for generation in range(iterations):
        new_population = []

        # Select the fittest parent
        top_parents = parent_selection(population)
        while len(new_population) != (generation_size):
            parent_index = random.randint(0,len(top_parents) - 1)

            parent = top_parents[parent_index]

            # Perform crossover of the parents
            if more_nodes:
                child_truck, child_drone = crossover2(parent, generation)
            elif not(more_nodes):
                child_truck, child_drone = crossover(parent, generation)
            
            child_time = fix_calculate_time(child_truck, child_drone, distance_matrix)
            
            child_truck_tuple = tuple(child_truck)
            if child_truck_tuple not in unique_routes or child_truck_tuple not in top_parents:
                unique_routes.add(child_truck_tuple)
                new_individual = {
                    "truck_only_route": parent['truck_only_route'],  # <- carry it forward
                    "truck_route": child_truck,
                    "drone_route": child_drone,
                    "total_time": child_time
                }
                new_population.append(new_individual)

        for i in range(len(top_parents)):
            new_population.append(top_parents[i])

        # When the genetic algorithm is nearing its end, the drones should be used where it can,
        # this fails sometimes for some reason for edge cases where the route is cut so it is hard
        # coded to use the drones maximally when the end of the algorithm is near
        if generation == 950:
            best_individual = min(population, key=lambda x: x['total_time'])
            best_truck = best_individual['truck_route']
            best_drone = best_individual['drone_route']
            
            optimized_truck, optimized_drone = optimize_drone_usage(best_truck, best_drone)
            
            best_individual['truck_route'] = optimized_truck
            best_individual['drone_route'] = optimized_drone
            best_individual['total_time'] = fix_calculate_time(optimized_truck, optimized_drone, distance_matrix)

        # Replace old generations with new generation
        population = new_population

        best_time = min(individual['total_time'] for individual in population)
        print(f'Generation {generation + 1}: Best time = {best_time:.2f} seconds')

    return population

"""
Checks whether the route obtained with the py2opt library does infact get rid of all crosses

Input:
- truck_routes: List representing the truck route
- coordinates: List representing the coordinates

Output:
- best_route: List representing the truck route without any crosses
"""
def fix_2opt(truck_route, coordinates):
    """
    Calculates the total distance of a given route.
    
    Input:
    - route: List representing the route
    - coordinates: List representing the coordinates
    
    Output:
    - total_distance: Total distance of the given route
    """
    def calculate_total_distance(route):
        total_distance = 0.0
        for i in range(len(route) - 1):
            total_distance += euclidean_distance(coordinates[route[i] - 1], coordinates[route[i + 1] - 1])
        total_distance += euclidean_distance(coordinates[route[-1] - 1], coordinates[route[0] - 1])
        return total_distance

    """
    Performs a 2-opt swap on a given route segment.
    
    Input:
    - route: List representing the route
    - i: Start index of the segment to be reversed
    - k: End index of the segment to be reversed
    
    Output:
    - new_route: New route after performing the 2-opt swap
    """
    def do_2opt_swap(route, i, k):
        new_route = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
        return new_route

    best_route = truck_route
    best_distance = calculate_total_distance(best_route)
    improvement = True

    while improvement:
        improvement = False
        for i in range(1, len(best_route) - 1):
            for k in range(i + 1, len(best_route)):
                new_route = do_2opt_swap(best_route, i, k)
                new_distance = calculate_total_distance(new_route)
                if new_distance < best_distance:
                    best_route = new_route
                    best_distance = new_distance
                    improvement = True

    return best_route

"""
Calculates the sending-out probability, this is an implementation of formula 1 of the paper

Input:
- generation: Which iteration the genetic algorithm is on

Output:
- probability: the sending-out probability
"""
def get_probability(generation):
    max_generation= 1000
    start_prob= 0.5
    end_prob= 1.0

    probability = start_prob + (end_prob - start_prob) * (generation / max_generation)

    if probability > 1:
        probability = 1
    
    return probability

"""
Performs crossover operation on a given route to generate new truck and drone routes as described in Algorithm 3 in the paper

Input:
- route: Dictionary containing the current truck route, drone route, and truck-only route
- generation: Current generation number (used for probability calculation)

Output:
- new_truck_route: List representing the new truck route
- drone_new: List representing the new drone route
"""
def crossover(route, generation):
    while True:
        truck = route['truck_route']
        drone = route['drone_route']
        truck_only_route = route['truck_only_route']
        
        start = random.randint(3, len(truck) - 4)
        end = random.randint(start + 3, len(truck) - 1)
        
        # Cuts up the truck route at random intervals
        truck_new = truck[start:end]
        
        drone_new = [node for node in truck_new if node in drone]
        
        # Selects the corresponding drone nodes
        if drone_new:
            drone_new = drone[drone.index(drone_new[0]): drone.index(drone_new[-1])]
        else:
            drone_new = []

        right = truck_only_route[truck_only_route.index(truck_new[-1]):len(truck_only_route)]
        left = truck_only_route[0:truck_only_route.index(truck_new[0])]

        remaining = right + left

        invalid_route = False

        # When there is a node missing, break try to find a new route where no nodes are missing. This happens for some unknown reason,
        # likely some edge case that is not handled correctly
        for node in range(len(truck_only_route)):
            if truck_only_route[node] not in drone_new and truck_only_route[node] not in truck_new and truck_only_route[node] not in remaining:
                invalid_route = True
                break
        
        if invalid_route:
            continue
        
        new_truck_route = truck_new.copy()
        new_truck_route.append(remaining[0])

        p = get_probability(generation)

        i = 0
        # Generate the remaining part of the route
        while i < len(remaining) - 2:
            drone_start = remaining[i]
            drone_target = remaining[i + 1]
            truck_next = remaining[i + 2]
            
            # This part is explained in the paper in Algorithm 3, when generating the remaining route
            if (random.choices([True, False], weights=[p, 1 - p])[0] and
                drone_start in new_truck_route):
                
                drone_new.append(drone_start)
                drone_new.append(drone_target)
                drone_new.append(truck_next)
                
                i += 1
            
            new_truck_route.append(remaining[i + 1])
            i += 1
        
        drone_new = remove_duplicates(drone_new)
        new_truck_route = remove_duplicates(new_truck_route)

        # Handle edge cases by maximising drone utility
        # (this fails sometimes for no reason why an additional check is added in the genetic algorithm function)
        if i == len(remaining) - 2:
            if new_truck_route[-1] not in drone_new:
                drone_new.append(new_truck_route[-1])
            drone_new.append(remaining[-1])
            drone_new.append(new_truck_route[0])
            new_truck_route.append(new_truck_route[0])
        
        return new_truck_route, drone_new

"""
Performs crossover operation on a given route to generate new truck and drone routes as described in Algorithm 4 in the paper

Input:
- route: Dictionary containing the current truck route, drone route, and truck-only route
- generation: Current generation number (used for probability calculation)

Output:
- new_truck_route: List representing the new truck route
- drone_new: List representing the new drone route
"""
def crossover2(route, gen):
    while True:
        truck = route['truck_route']
        drone = route['drone_route']
        truck_only_route = route['truck_only_route']
        
        start = random.randint(3, len(truck) - 4)
        end = random.randint(start + 3, len(truck) - 1)
        
        # Cuts up the truck route at random intervals
        truck_new = truck[start:end]
        
        drone_new = [node for node in truck_new if node in drone]
        
        # Selects the corresponding drone nodes
        if drone_new:
            drone_new = drone[drone.index(drone_new[0]): drone.index(drone_new[-1]) + 1]
        else:
            drone_new = []

        right = list(truck_only_route[truck_only_route.index(truck_new[-1]) + 1:])
        left = truck_only_route[:truck_only_route.index(truck_new[0])]
        
        remaining = right + left

        invalid_route = False

        # When there is a node missing, break try to find a new route where no nodes are missing. This happens for some unknown reason,
        # likely some edge case that is not handled correctly
        for node in range(len(truck_only_route)):
            if truck_only_route[node] not in drone_new and truck_only_route[node] not in truck_new and truck_only_route[node] not in remaining:
                invalid_route = True
                break
        
        if invalid_route:
            continue
        
        new_truck_route = truck_new.copy()
        new_truck_route.append(remaining[0])

        p = get_probability(gen)

        i = 0
        # Generate the remaining part of the route
        while len(remaining) > 3:
            # Choosing whether to send the drone or not using the sending-out probability
            send = random.choices([True, False], weights=[p, 1 - p])[0]
            choice = send * random.choices([1, 2, 3])[0]

            new_truck_route.append(remaining[i % len(remaining)])

            # This part is explained in the paper in Algorithm 4, when generating the remaining route
            if choice == 1:
                drone_new.append(remaining[i % len(remaining)])
                drone_new.append(remaining[(i + 1) % len(remaining)])
                drone_new.append(remaining[(i + 2) % len(remaining)])
                new_truck_route.append(remaining[(i + 2) % len(remaining)])
                remaining.pop((i + 1) % len(remaining))
                remaining.pop(i % len(remaining))
            
            elif choice == 2:
                drone_new.append(remaining[i % len(remaining)])
                drone_new.append(remaining[(i + 2) % len(remaining)])
                drone_new.append(remaining[(i + 1) % len(remaining)])
                new_truck_route.append(remaining[(i + 1) % len(remaining)])
                remaining.pop((i + 2) % len(remaining))
                remaining.pop(i % len(remaining))

            elif choice == 3:
                drone_new.append(remaining[i % len(remaining)])
                drone_new.append(remaining[(i + 3) % len(remaining)])
                drone_new.append(remaining[(i + 1) % len(remaining)])
                new_truck_route.append(remaining[(i + 1) % len(remaining)])
                remaining.pop((i + 3) % len(remaining))
                remaining.pop(i % len(remaining))
            
            elif choice == 0:
                new_truck_route.append(remaining[(i + 1) % len(remaining)])
                remaining.pop(i % len(remaining))

        drone_new = remove_duplicates(drone_new)
        new_truck_route = remove_duplicates(new_truck_route)

        remaining.pop(0)

        # Handle edge cases by maximising drone utility
        # (this fails sometimes for no reason why an additional check is added in the genetic algorithm function)
        if len(remaining) == 2:
            if new_truck_route[-1] not in drone_new:
                drone_new.append(new_truck_route[-1])
            drone_new.append(remaining[0])
            drone_new.append(remaining[1])
            drone_new.append(new_truck_route[0])
            new_truck_route.append(remaining[0])
            new_truck_route.append(new_truck_route[0])

        if len(remaining) == 1:
            if new_truck_route[-1] not in drone_new:
                drone_new.append(new_truck_route[-1])
            drone_new.append(remaining[0])
            drone_new.append(new_truck_route[0])
            new_truck_route.append(new_truck_route[0])

        return new_truck_route, drone_new

"""
Generates a number of truck routes using the py2opt library

Input:
- dist: 2D numpy array representing the distance matrix
- cities: List of all the nodes in the dataset in ascending order
- num: Specifies how many routes should be found

Output:
- l: List with truck only routes solved using 2-opt optimization
"""
def route_2opt(dist, cities, num):
    l = []
    for _ in range(num):
        solver = RouteFinder(dist, cities)
        best_distance, best_route = solver.solve()

        # Use the fix_2opt function to ensure there are no crosses
        best_route = fix_2opt(best_route, coordinates)
        routes = {
            "best_route": best_route,
        }
        l.append(routes)

    return l

"""
Ensures that the drone is used maximally when the crossover fails to do so for edge cases where the route is cut up

Input:
- truck_route: List representing the truck route
- drone_route: List representing the drone route

Output:
- truck_route: Modified list representing the truck route where drone is used maximally
- drone_route: Modified list representing the drone route where drone is used maximally
"""
def optimize_drone_usage(truck_route, drone_route):
    i = 0
    len_truck = len(truck_route)
    len_drone = len(drone_route)

    while i < len_truck:
        next_i = (i + 1) % len_truck
        next_next_i = (i + 2) % len_truck
        
        # If truck route and drone route have three consecutive overlapping nodes, delete the middle node from truck route
        if truck_route[i] in drone_route:
            drone_index = drone_route.index(truck_route[i])
            if (drone_route[(drone_index + 1) % len_drone] == truck_route[next_i] and
                drone_route[(drone_index + 2) % len_drone] == truck_route[next_next_i]):
                truck_route.pop(next_i)
                len_truck -= 1
                continue
        
        # If a node is in both truck and drone node, but the two next nodes are only truck nodes, add the drone to the route
        if truck_route[i] in drone_route:
            if truck_route[next_i] not in drone_route and truck_route[next_next_i] not in drone_route:
                drone_route.insert(drone_route.index(truck_route[i]) + 1, truck_route[next_i])
                len_truck -= 1
                drone_route.insert(drone_route.index(truck_route[i]) + 2, truck_route[next_next_i])
                truck_route.pop(next_i)
                i += 1
                continue
        
        # If a node is in the drone route and two nodes further is also in the drone route, but the middle one is not,
        # add the middle one to the drone route
        if truck_route[i] in drone_route and truck_route[next_next_i] in drone_route:
            if truck_route[next_i] not in drone_route:
                drone_route.insert(drone_route.index(truck_route[i]) + 1, truck_route[next_i])
                truck_route.pop(next_i)
                len_truck -= 1
                continue

        i += 1

    return truck_route, drone_route

if __name__ == '__main__':

    # Copy and paste the path to the file with the nodes
    filename = 'C:\\Users\\robin\\OneDrive\\Documenten\\Thesis\\TSPLIB Datasets\\eil51.tsp'

    # Copy and paste the path to the file with the optimal route
    optimal = read_optimal_route('C:\\Users\\robin\\OneDrive\\Documenten\\Thesis\\TSPLIB Datasets\\eil51.opt.tour')

    coordinates = read_tsp_file(filename)
    cities = list(range(1, len(coordinates) + 1))
    dist_matrix = calculate_distance_matrix(coordinates)
    best_routes = []

    # This variable decided how many times the Genetic Algorithm is run
    ga_runs = 10

    for i in range(ga_runs):
        print('-'*50)
        print(f"GA run number {i + 1}")

        # Change this to false to use one 2-opt start, for 10 2-opt starts choose true
        more_start = True

        # Change this to false to use 2-opt start, for optimal choose true
        choose_optimal = True

        # Change this to false to use crossover to send drone up to 1 node, to send drone up to 3 nodes choose true
        more_nodes = False

        if choose_optimal:
            route = optimal
        elif not(choose_optimal):
            if more_start:
                routes = route_2opt(dist_matrix, cities, 10)
                route = [route['best_route'] for route in routes]
            elif not(more_start):
                routes = route_2opt(dist_matrix, cities, 1)
                route = routes[0]['best_route']

        population_size_per_route = 20
        # Create initial population
        initial_population = create_initial_population(route, coordinates, population_size_per_route)

        # Run the genetic algorithm
        final_population = genetic_algorithm(initial_population, 100, 200, dist_matrix, more_nodes)
        best_individual = min(final_population, key=lambda x: x['total_time'])
        best_routes.append(best_individual)

    fastest_route = min(best_routes, key=lambda x: x['total_time'])

    print("Best route:", fastest_route)
    print(f"Quickest time after running 10 times: {fastest_route['total_time']}")
    print(f"Average time after running 10 times: {sum(ind['total_time'] for ind in best_routes) / ga_runs}")
    print(f"Slowest time after running 10 times: {max(best_routes, key=lambda x: x['total_time'])['total_time']}")

    plot_best_route(coordinates, fastest_route['truck_route'], fastest_route['drone_route'])