from dataclasses import dataclass, field

import heapq


@dataclass(frozen=True, order=True)
class Event:
    """
    Represents an individual event within the DES event calendar. 

    Attributes:
        timestamp (float): Time event occurs.

    """
    timestamp: float
    #TODO: All other fields in Event must have follow pattern below
    # key: type = field(compare=False)
    # This flag is necessary to allow heapq to sort events by timestamp



    

# NOTE TO SELF: This is a priority queue. Employ lazy sorting!
# TODO: 
class EventCalendar:
    """
    Event calendar for DES. 

    Attributes:
        
    
    Methods:
        is_empty(self) -> bool: returns True is the queue is empty.
    """
    def __init__(self):
        self.queue = []
        # self.queue: list[Event] = events



    def pop(self) -> Event:
        #TODO: Pop first member of queue
        return heapq.heappop(self.queue)

    def push(self, event: Event) -> None:
        heapq.heappush(self.queue, event) #pyright:ignore

    def is_empty(self) -> bool:
        return not bool(self.queue)


#TODO: RESOLVE UNDEFINED SEMANTICS
# How does info get sunk to a file?
# What is returned
class Simulator:
    def __init__(self, event_calendar: EventCalendar):
        self.event_calendar = event_calendar

    #TODO: Define event handling semantics and interface
    def handle_event(self, event: Event):
        raise NotImplementedError
    
    def simulate(self) -> None:
        while not self.event_calendar.is_empty():
            next_event: Event = self.event_calendar.pop()
