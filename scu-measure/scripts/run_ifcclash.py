import ifcopenshell
model = ifcopenshell.open('D:\\dev\\scu\\scu-main\\scu-measure\\ifc\\arc.ifc')
print(model.schema)

for inst in model:
    # It prints out entire entity as it appears in IFC file, e.g
    print("The STEP entity is: ", inst)
    # You can get info about attributes of an instance as you normally would, e.g. name, type, get_info()
    print(inst.get_info())
    # Get instance type
    print(inst.is_a())
    # Get instance name. To ensure you get instances that have attribute Name, simple IF statement will suffice.
    # For more information check submodule: ifcopenshell.entity_instance
    if hasattr(inst, "Name"):
        print(inst.Name)