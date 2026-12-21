# ROS 2 Jazzy with the plancheck node built and its tests passed.   docker build -t plancheck-ros ros2
FROM ros:jazzy-ros-base@sha256:72ddfbf080e5aa3f12270626523dbfd8f38a2becb494ef19d40850196bf33adb
SHELL ["/bin/bash", "-c"]
WORKDIR /ws
COPY plancheck_node src/plancheck_node
RUN source /opt/ros/jazzy/setup.bash \
 && colcon build --event-handlers console_direct+ \
 && colcon test --event-handlers console_direct+ --return-code-on-test-failure
RUN echo 'source /ws/install/setup.bash' >> /etc/bash.bashrc
